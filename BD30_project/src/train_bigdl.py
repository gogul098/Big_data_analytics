"""Train the same Mask R-CNN (MobileNetV3-FPN) through BigDL Orca on Spark.

  python train_bigdl.py --workers 4
Run in conda env bd30-bigdl (BigDL 2.4.0, Spark 3.1.3, PyTorch 1.13).

BigDL 2.4 supports only the spark / ray / horovod backends for PyTorch models
(the JVM-native "bigdl" engine was removed for PyTorch), so the "spark" backend is used:
Spark barrier tasks host the PyTorch workers. Same fairness rules as train_tdist.py.
"""
import argparse, json, os, sys, time

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)

import psutil
import torch
from bigdl.orca import init_orca_context, stop_orca_context
from bigdl.orca.learn.pytorch import Estimator
from bigdl.orca.learn.pytorch.callbacks.maincallback import MainCallback


class PaddedDetCollate:
    """Stack variable-size images into one zero-padded tensor (BigDL counts the batch from
    batch[0].shape[0]); the wrapper crops them back, so the model sees identical inputs."""

    def __call__(self, batch):
        imgs, tgts = zip(*batch)
        H = max(i.shape[1] for i in imgs)
        W = max(i.shape[2] for i in imgs)
        out = torch.zeros(len(imgs), 3, H, W)
        for k, im in enumerate(imgs):
            out[k, :, :im.shape[1], :im.shape[2]] = im
        return out, list(tgts)


class DetLoss(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, targets):
        crops = [im[:, :t["masks"].shape[-2], :t["masks"].shape[-1]] for im, t in zip(images, targets)]
        return sum(self.model(crops, list(targets)).values())


class DetectionCallback(MainCallback):
    """Detection models take targets inside forward() and return their own loss."""

    def on_iter_forward(self, runner):
        images, targets = runner.batch
        runner.output = None
        runner.loss = runner.model(images, targets)

    def on_train_forward(self, runner):
        self.on_iter_forward(runner)


def make_creators(cfg):
    def model_creator(config):
        import torch
        torch.set_num_threads(max(1, config["threads_total"] // config["workers"]))
        torch.manual_seed(config["seed"])
        from bd30.data import CocoSubset
        from bd30.model import build_model
        val = CocoSubset(split="val2017")
        return DetLoss(build_model(len(val.cats) + 1, val.init_ids))

    def optim_creator(model, config):
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.SGD(params, lr=config["lr"], momentum=0.9, weight_decay=1e-4)

    def train_loader(config, batch_size):
        from bd30.data import CocoSubset
        ds = CocoSubset(split="train2017", limit=config["train_limit"])
        if config["partition"] == "aware":
            # Proposed scheme: every worker computes the same assignment (deterministic in
            # seed + epoch) and streams only its own partition, so BigDL's sampler is bypassed.
            import torch.distributed as dist
            from bd30.data import PartitionStream, partition_aware_partitions
            rank, world = dist.get_rank(), dist.get_world_size()
            epoch = int(open(config["epoch_file"]).read())
            parts = partition_aware_partitions(ds, world, config["seed"], epoch)
            return torch.utils.data.DataLoader(PartitionStream(ds, parts[rank]), batch_size=batch_size,
                                               collate_fn=PaddedDetCollate(), num_workers=0)
        g = torch.Generator()
        g.manual_seed(config["seed"])
        # shuffle=True -> BigDL wraps it with a DistributedSampler (its default partitioning)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g,
                                           collate_fn=PaddedDetCollate(), num_workers=0)
    return model_creator, optim_creator, train_loader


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
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--out", default=os.path.expanduser("~/bd30_results"))
    a = ap.parse_args()
    name = f"bigdl_w{a.workers}" + ("_aware" if a.partition == "aware" else "")
    cfg = {"name": name, "workers": a.workers, "epochs": a.epochs, "global_batch": a.global_batch,
           "lr": a.lr, "threads_total": a.threads_total, "train_limit": a.train_limit,
           "val_limit": a.val_limit, "seed": a.seed, "partition": a.partition,
           "epoch_file": os.path.join(a.out, f".{name}.epoch")}
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    sc = init_orca_context(cluster_mode="local", cores=a.workers, memory="4g",
                           conf={"spark.ui.showConsoleProgress": "false"})
    import bigdl.orca
    m_c, o_c, tl = make_creators(cfg)
    est = Estimator.from_torch(model=m_c, optimizer=o_c, loss=None, config=cfg, backend="spark",
                               workers_per_node=a.workers, use_tqdm=False)
    from bd30.data import CocoSubset
    from bd30.engine import evaluate
    val = CocoSubset(split="val2017", limit=a.val_limit)
    history, clock = [], 0.0
    for ep in range(a.epochs):
        with open(cfg["epoch_file"], "w") as f:  # read by the workers' data creator
            f.write(str(ep))
        n0 = psutil.net_io_counters(pernic=True).get("lo")
        t0 = time.time()
        stats = est.fit(data=tl, epochs=1, batch_size=a.global_batch,
                        callbacks=[DetectionCallback()], profile=True)
        wall = time.time() - t0
        n1 = psutil.net_io_counters(pernic=True).get("lo")
        clock += wall
        s = stats[-1] if isinstance(stats, list) else stats
        n_img = float(s.get("num_samples", 0))
        torch.set_num_threads(a.threads_total)
        m = evaluate(est.get_model().model, val)
        rec = {"epoch": ep + 1, "train_wall_s": wall, "cum_train_s": clock,
               "img_per_s_cluster": n_img / wall, "mean_loss": float(s.get("train_loss", float("nan"))),
               "loopback_MB": (n1.bytes_sent - n0.bytes_sent) / 1e6 if n0 else None,
               "bigdl_stats": {k: (float(v) if hasattr(v, "__float__") else str(v)) for k, v in s.items()},
               **m}
        history.append(rec)
        print(f"[{name}] epoch {ep+1}: {rec['img_per_s_cluster']:.2f} img/s  loss {rec['mean_loss']:.3f}  "
              f"bbox mAP {m['bbox_mAP']:.4f}  segm mAP {m['segm_mAP']:.4f}  segm mAP50 {m['segm_mAP50']:.4f}",
              flush=True)
    from bd30.data import default_root
    from bd30.engine import machine_info
    res = {"framework": "BigDL Orca 2.4.0 (spark backend)", "run": name, "workers": a.workers,
           "partition": a.partition, "dataset": default_root(), "machine": machine_info(), "spark": sc.version, "torch": torch.__version__,
           "bigdl": "2.4.0", "config": cfg, "total_wall_s": time.time() - t_start, "epochs": history}
    path = os.path.join(a.out, f"{name}.json")
    json.dump(res, open(path, "w"), indent=2)
    print("Saved", path)
    stop_orca_context()
