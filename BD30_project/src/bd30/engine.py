"""Training step with timing breakdown + COCO mAP evaluation (boxes and masks)."""
import contextlib
import io
import json
import time

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def train_one_epoch(model, loader, optimizer, sync=None, log=None, max_steps=None):
    """Returns dict with img/s, data-wait time, compute time, mean loss.

    sync: optional callable run after each step (e.g. dist.barrier) to expose
    straggler wait separately from compute.
    """
    model.train()
    t_data = t_comp = t_sync = t_fwd = 0.0
    n_img, losses, step = 0, [], 0
    t0 = time.perf_counter()
    end = t0
    for images, targets in loader:
        t1 = time.perf_counter()
        t_data += t1 - end
        loss_dict = model(list(images), list(targets))
        loss = sum(loss_dict.values())
        t_fwd += time.perf_counter() - t1  # local work only (no gradient sync yet)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        t2 = time.perf_counter()
        t_comp += t2 - t1
        if sync:
            sync()
            t_sync += time.perf_counter() - t2
        n_img += len(images)
        losses.append(loss.item())
        step += 1
        if log and step % 20 == 0:
            log(f"  step {step} loss {np.mean(losses[-20:]):.3f}")
        end = time.perf_counter()
        if max_steps and step >= max_steps:
            break
    wall = time.perf_counter() - t0
    return {"images": n_img, "wall_s": wall, "img_per_s": n_img / wall, "data_s": t_data,
            "compute_s": t_comp, "forward_s": t_fwd, "sync_wait_s": t_sync, "loss": float(np.mean(losses)), "steps": step}


@torch.no_grad()
def evaluate(model, ds, batch_size=4):
    """COCO-style mAP for bbox and segm on the (subset) validation split."""
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, collate_fn=lambda b: tuple(zip(*b)))
    results = []
    t0 = time.perf_counter()
    for images, targets in loader:
        outs = model(list(images))
        for out, tgt in zip(outs, targets):
            s = float(tgt["scale"])
            img_id = int(tgt["image_id"])
            info = next(im for im in ds.images if im["id"] == img_id)
            H, W = info["height"], info["width"]
            for box, score, label, m in zip(out["boxes"], out["scores"], out["labels"], out["masks"]):
                x1, y1, x2, y2 = (box / s).tolist()
                mk = torch.nn.functional.interpolate(m[None], size=(H, W), mode="bilinear",
                                                     align_corners=False)[0, 0] > 0.5
                rle = mask_utils.encode(np.asfortranarray(mk.numpy().astype(np.uint8)))
                rle["counts"] = rle["counts"].decode()
                results.append({"image_id": img_id, "category_id": ds.label2cat[int(label)],
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                                "segmentation": rle})
    infer_s = time.perf_counter() - t0
    metrics = {"val_images": len(ds), "infer_s_per_img": infer_s / len(ds)}
    if not results:
        return {**metrics, "bbox_mAP": 0.0, "bbox_mAP50": 0.0, "segm_mAP": 0.0, "segm_mAP50": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ds.ann_file)
        dt = gt.loadRes(results)
        for iou in ("bbox", "segm"):
            E = COCOeval(gt, dt, iou)
            E.evaluate(); E.accumulate(); E.summarize()
            metrics[f"{iou}_mAP"] = float(E.stats[0])
            metrics[f"{iou}_mAP50"] = float(E.stats[1])
    return metrics


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def machine_info():
    """Hardware of the machine that produced a result (results from two laptops are compared)."""
    import os, platform
    import psutil
    cpu = platform.processor()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(),
            "ram_GB": round(psutil.virtual_memory().total / 1e9, 1),
            "label": os.environ.get("BD30_MACHINE", "")}
