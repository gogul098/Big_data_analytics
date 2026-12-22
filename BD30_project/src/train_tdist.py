"""Train Mask R-CNN (MobileNetV3-FPN) on the COCO subset.

  Single-node baseline (no Spark):  python train_tdist.py --workers 1 --no-spark
  TorchDistributor on Spark:        python train_tdist.py --workers 4 [--partition aware]

Fair-comparison rules: fixed global batch size and LR, fixed total CPU threads
(threads per worker = total // workers), same seed, same model, same data.
Run in conda env bd30-tdist.
"""
import argparse, json, os, sys, time

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)


def train_fn(cfg):
    import os, sys, time
    sys.path.insert(0, cfg["src"])
    import psutil, torch
    import torch.distributed as dist
    from bd30.data import (CocoSubset, IndexSubset, collate, default_partitions,
                           partition_aware_partitions, partition_report)
    from bd30.engine import train_one_epoch, evaluate

    distributed = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    torch.set_num_threads(max(1, cfg["threads_total"] // world))
    torch.manual_seed(cfg["seed"])

    from bd30.model import build_model
    train = CocoSubset(split="train2017", limit=cfg["train_limit"])
    val = CocoSubset(split="val2017", limit=cfg["val_limit"])
    model = build_model(len(train.cats) + 1, train.init_ids)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, weight_decay=1e-4)
    per_worker_bs = cfg["global_batch"] // world
    sync = dist.barrier if distributed else None
    log = (lambda m: print(f"[{cfg['name']}] {m}", flush=True)) if rank == 0 else None

    history, train_clock = [], 0.0
    for ep in range(cfg["epochs"]):
        if cfg["partition"] == "aware":
            parts = partition_aware_partitions(train, world, cfg["seed"], ep)
        else:
            parts = default_partitions(len(train), world, cfg["seed"], ep)
        loader = torch.utils.data.DataLoader(IndexSubset(train, parts[rank]), batch_size=per_worker_bs,
                                             shuffle=False, collate_fn=collate, num_workers=0)
        net0 = psutil.net_io_counters(pernic=True).get("lo")
        st = train_one_epoch(model, loader, opt, sync=sync, log=log, max_steps=cfg["max_steps"])
        net1 = psutil.net_io_counters(pernic=True).get("lo")
        st["epoch"] = ep + 1
        st["rank"] = rank
        st["loopback_MB"] = ((net1.bytes_sent - net0.bytes_sent) / 1e6) if net0 else None
        if ep == 0:
            st["partition_report"] = partition_report(train, parts)
        all_st = [None] * world
        if distributed:
            dist.all_gather_object(all_st, st)
        else:
            all_st = [st]
        if rank == 0:
            wall = max(s["wall_s"] for s in all_st)
            train_clock += wall
            m = evaluate(model.module if distributed else model, val)
            rec = {"epoch": ep + 1, "train_wall_s": wall, "cum_train_s": train_clock,
                   "img_per_s_cluster": sum(s["images"] for s in all_st) / wall,
                   "mean_loss": sum(s["loss"] for s in all_st) / world,
                   "workers": all_st, **m}
            history.append(rec)
            log(f"epoch {ep+1}: {rec['img_per_s_cluster']:.2f} img/s  loss {rec['mean_loss']:.3f}  "
                f"bbox mAP {m['bbox_mAP']:.4f}  segm mAP {m['segm_mAP']:.4f}  segm mAP50 {m['segm_mAP50']:.4f}")
        if distributed:
            dist.barrier()
    if distributed:
        # TorchDistributor may return any rank's value -> give every rank the full history
        box = [history if rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        history = box[0]
        dist.destroy_process_group()
    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--partition", choices=["default", "aware"], default="default")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--global-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--threads-total", type=int, default=8)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="debug: cap steps per epoch")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--no-spark", action="store_true", help="plain PyTorch single-node baseline")
    ap.add_argument("--out", default=os.path.expanduser("~/bd30_results"))
    a = ap.parse_args()
    name = ("single" if a.no_spark else f"tdist_w{a.workers}") + ("_aware" if a.partition == "aware" else "")
    cfg = {"name": name, "src": SRC, "epochs": a.epochs, "global_batch": a.global_batch, "lr": a.lr,
           "threads_total": a.threads_total, "train_limit": a.train_limit, "val_limit": a.val_limit,
           "max_steps": a.max_steps, "seed": a.seed, "partition": a.partition}
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    if a.no_spark:
        assert a.workers == 1
        hist = train_fn(cfg)
        spark_ver = None
    else:
        from pyspark.sql import SparkSession
        from pyspark.ml.torch.distributor import TorchDistributor
        spark = (SparkSession.builder.master(f"local[{a.workers}]").appName(f"bd30-{name}")
                 .config("spark.driver.memory", "2g").config("spark.ui.showConsoleProgress", "false")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
        spark_ver = spark.version
        hist = TorchDistributor(num_processes=a.workers, local_mode=True, use_gpu=False).run(train_fn, cfg)
        spark.stop()
    import torch
    from bd30.data import default_root
    from bd30.engine import machine_info
    res = {"framework": "PyTorch (no Spark)" if a.no_spark else "Spark TorchDistributor",
           "dataset": default_root(), "machine": machine_info(),
           "run": name, "workers": a.workers, "partition": a.partition, "spark": spark_ver,
           "torch": torch.__version__, "config": cfg, "total_wall_s": time.time() - t, "epochs": hist}
    path = os.path.join(a.out, f"{name}.json")
    json.dump(res, open(path, "w"), indent=2)
    print("Saved", path)
