# BD-30: BigDL vs Spark TorchDistributor (Data-Partition-Aware Distributed DL)

Project environment for the work described in `../BD-30 Literature Review Report.pdf`.

## Layout
```
BD30_project/
  env/setup_bd30.sh               installs both conda environments + clones YOLACT
  smoke_tests/                    same TinyCNN trained through each framework on Spark
    smoke_torchdistributor.py     (env bd30-tdist)
    smoke_bigdl.py [bigdl|spark]  (env bd30-bigdl)
  data/download_coco_subset.py    road-scene COCO 2017 subset (instance masks)
  third_party/yolact/             base-paper model source (cloned by setup)
~/bd30_data/  (inside Ubuntu)     datasets: kept OUT of OneDrive on purpose
```

## Two environments, and why
| | `bd30-tdist` | `bd30-bigdl` |
|---|---|---|
| Framework | Spark TorchDistributor (PyTorch DDP) | BigDL Orca 2.4.0 |
| Spark | 3.5.10 (`/opt/spark`) | 3.1.3 (bundled with BigDL) |
| Python / PyTorch | 3.11 / 2.x CPU | 3.9 / 1.13.1 CPU |
| Java | 17 | 8 |

BigDL was archived by Intel in June 2026. Its last release only supports Spark 3.1, Python ≤ 3.9 and
Java 8/11, so it cannot share Spark 3.5. Each env sets its own `JAVA_HOME`/`SPARK_HOME` automatically on
`conda activate`. Both use **CPU PyTorch** so the comparison is fair (BigDL is CPU-only, as in the base paper).
Record this version difference as a threat to validity in the report.

## Setup (after `setup/setup_wsl.sh`)
```bash
cd "/mnt/c/Users/<you>/OneDrive/Desktop/big data_analytics/BD30_project/env"
sudo bash setup_bd30.sh          # ~3-4 GB download, 15-30 min
```
Or run `setup\setup_windows.ps1`, which runs both setup scripts.

## Verify
```bash
conda activate bd30-tdist && python smoke_tests/smoke_torchdistributor.py
conda activate bd30-bigdl && python smoke_tests/smoke_bigdl.py bigdl   # native BigDL engine
conda activate bd30-bigdl && python smoke_tests/smoke_bigdl.py spark   # BigDL PySpark backend
```
Each prints `SMOKE TEST PASSED`.

## Data
- **COCO subset**: `python data/download_coco_subset.py --train 2000 --val 500`
  (classes: person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign).
- **IDD (Indian Driving Dataset)**: requires free registration at https://idd.insaan.iiit.ac.in/
  Download *IDD Segmentation (IDD 20k Part I)*. `data/convert_idd.py` converts it to the same COCO
  layout (`~/bd30_data/idd_coco`); select it with `export BD30_DATA=~/bd30_data/idd_coco`.
  The two-laptop IDD experiment (BigDL on one laptop, TorchDistributor on the other) is
  described in [TWO_LAPTOPS.md](TWO_LAPTOPS.md) and run with `run_idd.sh`.

## Notes
- This laptop has an RTX 3050 4 GB. For a GPU single-node baseline, create a third env with
  CUDA PyTorch. Keep the framework comparison itself on CPU.
- Measure network bytes from the Spark UI (http://localhost:4040, shuffle read/write) plus
  `psutil.net_io_counters()`; on one laptop, "nodes" are local Spark workers.
