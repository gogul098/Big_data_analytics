"""COCO-subset instance segmentation dataset + partitioning strategies (default vs partition-aware)."""
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

IMG_SIZE = 320  # longest side after resize (CPU-feasible)


def default_root():
    """Dataset folder in COCO layout. Set BD30_DATA to switch datasets (e.g. ~/bd30_data/idd_coco)."""
    return os.path.expanduser(os.environ.get("BD30_DATA", "~/bd30_data/coco_subset"))


class CocoSubset(torch.utils.data.Dataset):
    """Returns (image[3,H,W] float 0..1, target dict) in torchvision detection format."""

    def __init__(self, root=None, split="train2017", limit=None):
        self.root = root or default_root()
        self.split = split
        ann = json.load(open(os.path.join(self.root, f"instances_{split}_subset.json")))
        self.cats = sorted(c["id"] for c in ann["categories"])
        self.cat_names = {c["id"]: c["name"] for c in ann["categories"]}
        self.cat2label = {c: i + 1 for i, c in enumerate(self.cats)}  # 0 = background
        # COCO class used to initialise each class's box-classifier row (IDD classes map onto COCO ones)
        init = {c["id"]: c.get("coco_init_id", c["id"]) for c in ann["categories"]}
        self.init_ids = [init[c] for c in self.cats]
        self.label2cat = {v: k for k, v in self.cat2label.items()}
        self.images = sorted(ann["images"], key=lambda im: im["id"])
        if limit:
            self.images = self.images[:limit]
        by_img = {}
        for a in ann["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        self.anns = by_img
        self.ann_file = os.path.join(self.root, f"instances_{split}_subset.json")

    def __len__(self):
        return len(self.images)

    # cheap per-image statistics used by the partitioners (no pixel decoding)
    def stats(self, i):
        im = self.images[i]
        anns = self.anns.get(im["id"], [])
        hist = np.zeros(len(self.cats) + 1)
        for a in anns:
            hist[self.cat2label[a["category_id"]]] += 1
        return {"pixels": im["width"] * im["height"], "instances": len(anns), "class_hist": hist}

    def __getitem__(self, i):
        im = self.images[i]
        img = Image.open(os.path.join(self.root, self.split, im["file_name"])).convert("RGB")
        w, h = img.size
        s = IMG_SIZE / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        boxes, labels, masks = [], [], []
        for a in self.anns.get(im["id"], []):
            x, y, bw, bh = a["bbox"]
            if bw < 1 or bh < 1:
                continue
            seg = a["segmentation"]
            if isinstance(seg, list):
                rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
            elif isinstance(seg["counts"], list):
                rle = mask_utils.frPyObjects(seg, h, w)
            else:
                rle = seg
            m = mask_utils.decode(rle)
            m = np.array(Image.fromarray(m * 255).resize((nw, nh), Image.NEAREST)) > 127
            if m.sum() == 0:
                continue
            boxes.append([x * s, y * s, (x + bw) * s, (y + bh) * s])
            labels.append(self.cat2label[a["category_id"]])
            masks.append(m)
        img_t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "masks": torch.from_numpy(np.stack(masks)).to(torch.uint8) if masks
            else torch.zeros((0, nh, nw), dtype=torch.uint8),
            "image_id": torch.tensor(im["id"]),
            "scale": torch.tensor(s),
        }
        return img_t, target


def collate(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------- partitioning
def default_partitions(n_items, world, seed=0, epoch=0):
    """Same assignment as torch DistributedSampler(shuffle=True): random shuffle, round-robin."""
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    idx = torch.randperm(n_items, generator=g).tolist()
    total = int(np.ceil(n_items / world)) * world
    idx += idx[: total - len(idx)]
    return [idx[r:total:world] for r in range(world)]


def partition_aware_partitions(ds, world, seed=0, epoch=0):
    """Partition-aware assignment (proposed): balance per-worker cost and class composition.

    cost(image) ~ pixels * (1 + instances): mask-head work grows with instance count.
    Greedy longest-processing-time packing on cost, tie-broken toward the partition whose
    class histogram is furthest from the global class distribution.
    """
    rng = random.Random(seed + epoch)
    st = [ds.stats(i) for i in range(len(ds))]
    cost = np.array([s["pixels"] * (1 + s["instances"]) for s in st], dtype=float)
    glob = np.sum([s["class_hist"] for s in st], axis=0)
    glob = glob / max(glob.sum(), 1)
    order = sorted(range(len(ds)), key=lambda i: (-cost[i], rng.random()))
    per = int(np.ceil(len(ds) / world))
    parts = [[] for _ in range(world)]
    load = np.zeros(world)
    hist = np.zeros((world, len(glob)))
    for i in order:
        open_ = [r for r in range(world) if len(parts[r]) < per]
        lo = min(load[r] for r in open_)
        cand = [r for r in open_ if load[r] <= lo + cost[i]]  # near-least-loaded

        def gain(r):
            h = hist[r] + st[i]["class_hist"]
            return -np.abs(h / max(h.sum(), 1) - glob).sum()
        r = max(cand, key=gain)
        parts[r].append(i)
        load[r] += cost[i]
        hist[r] += st[i]["class_hist"]
    for p in parts:  # pad to equal length (DDP needs equal step counts)
        while len(p) < per:
            p.append(p[rng.randrange(len(p))])
        rng.shuffle(p)
    return parts


def partition_report(ds, parts):
    """Imbalance metrics for a list of index partitions."""
    st = [ds.stats(i) for i in range(len(ds))]
    cost = np.array([s["pixels"] * (1 + s["instances"]) for s in st], dtype=float)
    glob = np.sum([s["class_hist"] for s in st], axis=0)
    glob = glob / glob.sum()
    loads = np.array([cost[p].sum() for p in parts])
    hell = []
    for p in parts:
        h = np.sum([st[i]["class_hist"] for i in p], axis=0)
        h = h / max(h.sum(), 1)
        hell.append(np.sqrt(0.5 * np.sum((np.sqrt(h) - np.sqrt(glob)) ** 2)))
    return {"cost_max_over_mean": float(loads.max() / loads.mean()),
            "cost_cv": float(loads.std() / loads.mean()),
            "hellinger_mean": float(np.mean(hell)), "hellinger_max": float(np.max(hell))}


class IndexSubset(torch.utils.data.Dataset):
    def __init__(self, ds, idx):
        self.ds, self.idx = ds, list(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


class PartitionStream(torch.utils.data.IterableDataset):
    """One worker's partition as an iterable dataset.

    BigDL wraps every map-style dataset in its own DistributedSampler (random shuffle +
    round-robin); an IterableDataset is left alone, which lets a worker read exactly the
    partition chosen by default_partitions / partition_aware_partitions."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, list(idx)

    def __len__(self):
        return len(self.idx)

    def __iter__(self):
        for i in self.idx:
            yield self.ds[i]
