"""Download a road-scene COCO 2017 subset (instance segmentation) for BD-30.

Only the annotation zip (~250 MB) and the selected images are downloaded.
Classes are restricted to those that also exist in the Indian Driving Dataset.

Usage:  python download_coco_subset.py --train 2000 --val 500 --out ~/bd30_data/coco_subset
Uses only the Python standard library.
"""
import argparse, json, os, random, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ROAD_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"]


def subset(ann_file, n, out_dir, split, seed):
    coco = json.load(open(ann_file))
    keep_cats = [c for c in coco["categories"] if c["name"] in ROAD_CLASSES]
    keep_ids = {c["id"] for c in keep_cats}
    anns = [a for a in coco["annotations"] if a["category_id"] in keep_ids and not a.get("iscrowd", 0)]
    img_ids = sorted({a["image_id"] for a in anns})
    random.Random(seed).shuffle(img_ids)
    chosen = set(img_ids[:n])
    images = [im for im in coco["images"] if im["id"] in chosen]
    anns = [a for a in anns if a["image_id"] in chosen]
    img_dir = os.path.join(out_dir, split)
    os.makedirs(img_dir, exist_ok=True)

    def fetch(im):
        p = os.path.join(img_dir, im["file_name"])
        if not os.path.exists(p):
            urllib.request.urlretrieve(im["coco_url"], p)
    with ThreadPoolExecutor(16) as ex:
        for i, _ in enumerate(ex.map(fetch, images), 1):
            if i % 200 == 0 or i == len(images):
                print(f"  {split}: {i}/{len(images)} images", flush=True)
    out = {"info": coco.get("info", {}), "licenses": coco.get("licenses", []),
           "images": images, "annotations": anns, "categories": keep_cats}
    json.dump(out, open(os.path.join(out_dir, f"instances_{split}_subset.json"), "w"))
    print(f"  {split}: {len(images)} images, {len(anns)} instances, {len(keep_cats)} classes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--out", default=os.path.expanduser("~/bd30_data/coco_subset"))
    ap.add_argument("--seed", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zpath = os.path.join(a.out, "annotations_trainval2017.zip")
    if not os.path.exists(os.path.join(a.out, "annotations", "instances_val2017.json")):
        if not os.path.exists(zpath):
            print("Downloading COCO annotations (~250 MB)...", flush=True)
            urllib.request.urlretrieve(ANN_URL, zpath)
        zipfile.ZipFile(zpath).extractall(a.out)
    subset(os.path.join(a.out, "annotations", "instances_train2017.json"), a.train, a.out, "train2017", a.seed)
    subset(os.path.join(a.out, "annotations", "instances_val2017.json"), a.val, a.out, "val2017", a.seed)
    print("Done ->", a.out)
