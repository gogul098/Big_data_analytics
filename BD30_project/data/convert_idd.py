"""Convert the Indian Driving Dataset (IDD Segmentation, "IDD 20k Part I") to the COCO layout
used by every BD-30 trainer, so the same code trains on COCO and IDD.

  python data/convert_idd.py --src ~/bd30_data/idd_raw            # extracted dataset folder
  python data/convert_idd.py --src ~/Downloads/idd-segmentation.tar.gz   # or the archive itself

Input (found anywhere under --src):
  leftImg8bit/{train,val}/<seq>/<frame>_leftImg8bit.png
  gtFine/{train,val}/<seq>/<frame>_gtFine_polygons.json   (Cityscapes-style polygons)

Output (--out, default ~/bd30_data/idd_coco):
  train2017/*.jpg, val2017/*.jpg                 images resized so the longest side is --size px
  instances_{train2017,val2017}_subset.json      COCO instance annotations (RLE masks)
The split folders keep the COCO names so the trainers need no changes; select the dataset
with  export BD30_DATA=~/bd30_data/idd_coco

Masks: polygons are drawn in file order, later ones on top (Cityscapes/IDD convention), so
each instance mask holds only its visible pixels. "*group" labels (crowds) are skipped.
"""
import argparse
import glob
import json
import os
import random
import tarfile
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils

# IDD instance class -> (BD-30 class, COCO class id used to initialise its classifier row)
CLASSES = [  # (name, coco_init_id)
    ("person", 1), ("rider", 1), ("motorcycle", 4), ("bicycle", 2), ("autorickshaw", 3),
    ("car", 3), ("truck", 8), ("bus", 6), ("vehicle fallback", 3), ("animal", 21),
]
MERGE = {"caravan": "truck", "trailer": "truck", "train": "bus"}  # rare in IDD
CAT_ID = {n: i + 1 for i, (n, _) in enumerate(CLASSES)}


def find_pairs(src, split):
    pairs = []
    for js in glob.glob(os.path.join(src, "**", "gtFine", split, "*", "*_gtFine_polygons.json"),
                        recursive=True):
        root = js.split(os.sep + "gtFine" + os.sep)[0]
        seq = os.path.basename(os.path.dirname(js))
        frame = os.path.basename(js)[: -len("_gtFine_polygons.json")]
        for ext in (".png", ".jpg"):
            img = os.path.join(root, "leftImg8bit", split, seq, frame + "_leftImg8bit" + ext)
            if os.path.exists(img):
                pairs.append((img, js, f"{seq}_{frame}"))
                break
    return sorted(pairs, key=lambda p: p[2])


def convert_one(job):
    img_path, js_path, stem, out_dir, size, image_id = job
    ann = json.load(open(js_path))
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    s = size / max(W, H)
    w, h = max(1, round(W * s)), max(1, round(H * s))
    im.resize((w, h), Image.BILINEAR).save(os.path.join(out_dir, stem + ".jpg"), quality=90)

    # paint every polygon (stuff included, for correct occlusion) into an index map
    canvas = Image.new("I", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    objs = [o for o in ann.get("objects", []) if not o.get("deleted", 0)]
    for k, o in enumerate(objs, start=1):
        poly = [(x * s, y * s) for x, y in o.get("polygon", [])]
        if len(poly) >= 3:
            draw.polygon(poly, fill=k)
    idx = np.array(canvas)
    anns = []
    for k, o in enumerate(objs, start=1):
        label = MERGE.get(o["label"], o["label"])
        if label not in CAT_ID:
            continue
        m = np.asfortranarray((idx == k).astype(np.uint8))
        if m.sum() < 4:
            continue
        rle = mask_utils.encode(m)
        x, y, bw, bh = (float(v) for v in mask_utils.toBbox(rle))
        rle["counts"] = rle["counts"].decode("ascii")
        anns.append({"image_id": image_id, "category_id": CAT_ID[label], "segmentation": rle,
                     "area": float(mask_utils.area(rle)), "bbox": [x, y, bw, bh], "iscrowd": 0})
    return {"id": image_id, "file_name": stem + ".jpg", "width": w, "height": h}, anns


def extract(archive, dest):
    print(f"Extracting {archive} -> {dest} (needs about as much free space as the archive) ...")
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".zip"):
        zipfile.ZipFile(archive).extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="extracted IDD folder, or the .tar.gz/.zip archive")
    ap.add_argument("--out", default=os.path.expanduser("~/bd30_data/idd_coco"))
    ap.add_argument("--size", type=int, default=640, help="longest image side after resize")
    ap.add_argument("--train", type=int, default=None, help="optional random subset size (seed 30)")
    ap.add_argument("--val", type=int, default=None)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    src = os.path.expanduser(a.src)
    if os.path.isfile(src):
        src = extract(src, os.path.join(os.path.dirname(a.out), "idd_raw"))

    cats = [{"id": CAT_ID[n], "name": n, "coco_init_id": c} for n, c in CLASSES]
    for split, coco_split, limit in (("train", "train2017", a.train), ("val", "val2017", a.val)):
        pairs = find_pairs(src, split)
        if not pairs:
            raise SystemExit(f"No IDD '{split}' images found under {src} "
                             "(expected leftImg8bit/{split}/... and gtFine/{split}/...)")
        if limit and limit < len(pairs):
            pairs = sorted(random.Random(30).sample(pairs, limit), key=lambda p: p[2])
        out_dir = os.path.join(a.out, coco_split)
        os.makedirs(out_dir, exist_ok=True)
        jobs = [(img, js, stem, out_dir, a.size, i + 1) for i, (img, js, stem) in enumerate(pairs)]
        images, annotations = [], []
        with Pool(a.procs) as pool:
            for n, (im, anns) in enumerate(pool.imap(convert_one, jobs, chunksize=8), 1):
                images.append(im)
                annotations.extend(anns)
                if n % 500 == 0 or n == len(jobs):
                    print(f"  {split}: {n}/{len(jobs)} images", flush=True)
        for i, an in enumerate(annotations, 1):
            an["id"] = i
        path = os.path.join(a.out, f"instances_{coco_split}_subset.json")
        json.dump({"images": images, "annotations": annotations, "categories": cats}, open(path, "w"))
        counts = {c["name"]: 0 for c in cats}
        for an in annotations:
            counts[cats[an["category_id"] - 1]["name"]] += 1
        print(f"{split}: {len(images)} images, {len(annotations)} instances -> {path}")
        print("   ", counts)
    print(f"Done. Use it with:  export BD30_DATA={a.out}")


if __name__ == "__main__":
    main()
