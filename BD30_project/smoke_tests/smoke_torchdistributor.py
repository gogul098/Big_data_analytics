"""Smoke test: PyTorch DDP training launched on Spark executors via TorchDistributor.
Run in env bd30-tdist:   python smoke_torchdistributor.py
"""
import os, sys, time
from pyspark.sql import SparkSession
from pyspark.ml.torch.distributor import TorchDistributor

HERE = os.path.dirname(os.path.abspath(__file__))
NUM_PROC = 2


def train_fn(here, epochs=2):
    import sys, time, torch, torch.distributed as dist
    sys.path.insert(0, here)
    from common import TinyCNN, synthetic_dataset
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)
    ds = synthetic_dataset()
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True)
    dl = DataLoader(ds, batch_size=64, sampler=sampler)
    model = DDP(TinyCNN())
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    lossf = torch.nn.CrossEntropyLoss()
    t0, seen = time.time(), 0
    for ep in range(epochs):
        sampler.set_epoch(ep)
        correct = total = 0
        for x, y in dl:
            opt.zero_grad(); out = model(x); loss = lossf(out, y); loss.backward(); opt.step()
            correct += (out.argmax(1) == y).sum().item(); total += len(y); seen += len(y)
        if rank == 0:
            print(f"[TorchDistributor] epoch {ep+1} loss={loss.item():.3f} train_acc={correct/total:.3f}", flush=True)
    elapsed = time.time() - t0
    dist.destroy_process_group()
    return {"rank": rank, "world": world, "seconds": elapsed, "img_per_s_this_worker": seen / elapsed,
            "final_acc": correct / total}


if __name__ == "__main__":
    spark = (SparkSession.builder.master(f"local[{NUM_PROC}]").appName("bd30-smoke-tdist")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    print("Spark", spark.version, "| python", sys.version.split()[0])
    t = time.time()
    res = TorchDistributor(num_processes=NUM_PROC, local_mode=True, use_gpu=False).run(train_fn, HERE)
    print("Result (rank 0):", res)
    print(f"TOTAL wall time {time.time()-t:.1f}s")
    ok = res and res["world"] == NUM_PROC and res["final_acc"] > 0.4
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    spark.stop()
    sys.exit(0 if ok else 1)
