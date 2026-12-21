"""Smoke test: the same TinyCNN trained through BigDL Orca on Spark.
Run in env bd30-bigdl:   python smoke_bigdl.py [bigdl|spark]

backend "bigdl": BigDL's native engine (model runs inside Spark tasks, parameters
                 synchronised through Spark's block manager - the base paper's design; needs jep)
backend "spark": BigDL runs PyTorch workers inside PySpark tasks.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
from common import TinyCNN, synthetic_dataset
from bigdl.orca import init_orca_context, stop_orca_context
from bigdl.orca.learn.pytorch import Estimator
from bigdl.orca.learn.metrics import Accuracy

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "bigdl"
CORES, EPOCHS, BS = 2, 2, 64


def loader_creator(config, batch_size):
    return torch.utils.data.DataLoader(synthetic_dataset(), batch_size=batch_size, shuffle=True)


sc = init_orca_context(cluster_mode="local", cores=CORES, memory="2g")
print("BigDL backend:", BACKEND, "| Spark", sc.version, "| torch", torch.__version__)
t = time.time()
if BACKEND == "bigdl":
    from bigdl.orca.learn.optimizers import SGD
    from bigdl.orca.learn.optimizers.schedule import Default
    est = Estimator.from_torch(model=TinyCNN(), loss=torch.nn.CrossEntropyLoss(),
                               optimizer=SGD(learningrate=0.1, momentum=0.9, learningrate_schedule=Default()),
                               metrics=[Accuracy()], backend="bigdl")
    est.fit(data=loader_creator, epochs=EPOCHS, batch_size=BS)
    res = est.evaluate(data=loader_creator, batch_size=BS)
else:
    def model_creator(config): return TinyCNN()
    def optim_creator(model, config): return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    est = Estimator.from_torch(model=model_creator, optimizer=optim_creator,
                               loss=torch.nn.CrossEntropyLoss(), metrics=[Accuracy()],
                               backend="spark", workers_per_node=CORES, use_tqdm=False)
    est.fit(data=loader_creator, epochs=EPOCHS, batch_size=BS)
    res = est.evaluate(data=loader_creator, batch_size=BS)
elapsed = time.time() - t
print("Eval:", res)
acc = [v for k, v in res.items() if "ccuracy" in k]
acc = float(acc[0]) if acc else 0.0
print(f"TOTAL train+eval {elapsed:.1f}s  ~{2048*EPOCHS/elapsed:.0f} img/s")
print("SMOKE TEST", "PASSED" if acc > 0.4 else "FAILED")
stop_orca_context()
sys.exit(0 if acc > 0.4 else 1)
