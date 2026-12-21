# Big Data Analytics (22AIE312): BD-30

**BigDL vs Spark TorchDistributor: Data-Partition-Aware Distributed Deep Learning**

G. Gogulakrishnan (CH.SC.U4AIE24019) · HR Dhanush (CH.SC.U4AIE24024) · Amrita Vishwa Vidyapeetham

| Folder | What it contains |
|---|---|
| `setup/` | One-shot environment setup for Ubuntu on WSL: Java 17, Hadoop 3.5.0, Scala 2.12.18, Spark 3.5.10, MongoDB 8.0 (`setup_windows.ps1`, `setup_wsl.sh`, `SETUP.md`) |
| `BD30_project/env/` | The two project conda environments: `bd30-tdist` (Spark 3.5.10 + TorchDistributor) and `bd30-bigdl` (BigDL 2.4.0 + Spark 3.1.3) |
| `BD30_project/data/` | COCO road-scene subset downloader |
| `BD30_project/src/` | Shared dataset/model/engine (`bd30/`), `train_tdist.py`, `train_bigdl.py`, `partition_analysis.py` |
| `BD30_project/smoke_tests/` | Minimal checks that each framework trains on Spark |
| `BD30_project/results/` | Raw JSON results of every run |
| `BD30_project/report/` | Figure and Word-report generators |

## Reproduce Review 1
```bash
# 1. environment (Windows): right-click setup/setup_windows.ps1 -> Run with PowerShell
# 2. data (inside Ubuntu)
python3 BD30_project/data/download_coco_subset.py --train 1000 --val 200
# 3. all experiments (~3.5 h on 8 CPU threads)
bash BD30_project/run_all.sh 3
```
See `BD30_project/README.md` for details.
