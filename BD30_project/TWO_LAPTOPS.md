# BD-30 on IDD: two-laptop experiment

Each laptop trains **one framework** on the full Indian Driving Dataset (IDD), with the same model,
data, seed, global batch size and learning rate:

| Laptop | Command | Runs |
|---|---|---|
| A | `bash run_idd.sh bigdl` | BigDL Orca, default and partition-aware, 4 and 8 workers |
| B | `bash run_idd.sh tdist` | Spark TorchDistributor, default and partition-aware, 4 and 8 workers, plus the 1-process baseline |

The laptops do not talk to each other while training. Each runs Spark on its own CPUs, and the
results are combined through GitHub. Being on the same Wi-Fi is not needed.

## Why there is a calibration step

The two laptops have different CPUs. If BigDL runs only on laptop A and TorchDistributor only on
laptop B, a raw images/s comparison would mostly measure the hardware. So before the main runs,
**both laptops run the same short job with both frameworks** (400 images, 1 epoch, 4 workers,
plus a 1-process baseline). This gives two fair comparisons for the report:

1. **Same-hardware comparison:** BigDL vs TorchDistributor measured on one laptop (the calibration runs).
2. **Normalised full-scale comparison:** each main run's speed-up over the 1-process baseline
   *on its own laptop*, and the calibration ratio between the two laptops.

## Steps for each laptop (once)

1. Clone the repository (cloning, not *Download ZIP*, so results can be pushed back):
   `git clone https://github.com/gogul098/Big_data_analytics.git` in PowerShell, for example on the
   Desktop. Your friend needs to be added as a collaborator on GitHub
   (*Settings → Collaborators*) to push.
2. Right-click `setup\setup_windows.ps1` → **Run with PowerShell**.
   - First time: it installs Ubuntu 24.04 (WSL). Restart if asked, open *Ubuntu 24.04* from the
     Start menu, create a username and password, then run the script again.
   - Second time: it installs Java, Hadoop, Spark, MongoDB and both BD-30 environments
     (BigDL and TorchDistributor). This takes 30–60 minutes and needs about 10 GB of free disk.
   - If it reports *Ubuntu has no internet*: open `C:\Users\<you>\.wslconfig`, put `#` in front of
     `networkingMode=mirrored`, run `wsl --shutdown` in PowerShell, and run the script again.
3. Download IDD (free registration): https://idd.insaan.iiit.ac.in/ →
   **IDD Segmentation (IDD 20k Part I)**. Keep the archive in your Windows Downloads folder.
   Converting needs about 2× the archive size of free disk space; the archive can be deleted afterwards.

## Run (each laptop)

Open *Ubuntu 24.04* and go to the project folder (change the path to where you unzipped it):

```bash
cd "/mnt/c/Users/<you>/Desktop/Big_data_analytics/BD30_project"
IDD_SRC="/mnt/c/Users/<you>/Downloads/idd-segmentation.tar.gz" bash run_idd.sh bigdl   # laptop A
IDD_SRC="/mnt/c/Users/<you>/Downloads/idd-segmentation.tar.gz" bash run_idd.sh tdist   # laptop B
```

The first run converts IDD once (into `~/bd30_data/idd_coco`, images shrunk to 640 px), then
runs the calibration and the main runs. Logs are in `~/bd30_results/idd/<framework>/logs/`.

**If it stops** (laptop sleeps, window closed, power cut), run the same command again. Finished runs
are skipped and only the run in progress starts over. Keep the laptop plugged in, turn sleep off,
and close heavy apps such as browsers while it trains.

### Settings

Put any of these in front of the command, for example `EPOCHS=5 WORKERS="4" bash run_idd.sh tdist`:

| Variable | Default | Meaning |
|---|---|---|
| `EPOCHS` | 3 | Epochs per main run |
| `WORKERS` | `"4 8"` | Worker counts to run (skipped if larger than the CPU count) |
| `THREADS` | all CPUs in Ubuntu | Total CPU threads, divided among the workers |
| `TRAIN_LIMIT`, `VAL_LIMIT` | all images | Use a random subset (seed 30) to save time |
| `BASELINE` | 1 on tdist, 0 on bigdl | Also run the full 1-process baseline |

Rough time on a CPU laptop: about 1–2 images/s at 4 workers, so one epoch of IDD Part I
(~7,000 training images) takes 1–2 hours. With the defaults expect several hours per laptop;
`TRAIN_LIMIT=3000` makes a quicker first pass.

## Collect the results

Every finished run is copied into `BD30_project/results/idd/<framework>/` (calibration runs in
`calib/`). On each laptop, commit and push that folder:

```bash
git add BD30_project/results/idd && git commit -m "IDD results from <framework> laptop" && git push
```

Each result file also records the laptop's CPU model, CPU count and RAM, so the report can state
which hardware produced which numbers.
