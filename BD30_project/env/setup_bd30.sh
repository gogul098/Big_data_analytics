#!/usr/bin/env bash
# =============================================================================
# BD-30  BigDL vs Spark TorchDistributor - project environment (Ubuntu / WSL)
#
# Creates two conda (Miniforge) environments so both frameworks run on their
# supported stacks with the SAME model code and data:
#
#   bd30-tdist : Python 3.11 | PySpark 3.5.10 (TorchDistributor) | PyTorch 2.x CPU | Java 17
#   bd30-bigdl : Python 3.9  | BigDL 2.4.0 (+ its PySpark 3.1.3)  | PyTorch 1.13 CPU | Java 8
#
# BigDL was archived by Intel (June 2026); its last release supports only
# Spark 3.1 / Python <=3.9 / Java 8-11, hence the separate environment.
#
# Run AFTER setup/setup_wsl.sh.   Usage:  sudo bash setup_bd30.sh
# Safe to re-run.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(dirname "$HERE")"

# ---------- part 1: system packages (root) ----------
if [ "$(id -u)" -eq 0 ]; then
  U="${TARGET_USER:-${SUDO_USER:-}}"
  [ -n "$U" ] && [ "$U" != root ] || { echo "Run with sudo from your normal user (or set TARGET_USER)."; exit 1; }
  export DEBIAN_FRONTEND=noninteractive
  echo "==> apt: Java 8 (for BigDL/Spark 3.1), build tools, git"
  apt-get update -y
  apt-get install -y openjdk-8-jdk-headless build-essential git curl wget unzip libgl1 libglib2.0-0
  exec sudo -H -u "$U" bash "$HERE/setup_bd30.sh"
fi

# ---------- part 2: user-level (conda envs) ----------
log(){ echo -e "\n\033[1;36m==> $*\033[0m"; }
CONDA_DIR="$HOME/miniforge3"
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  log "Installing Miniforge (conda-forge only, no Anaconda ToS needed)"
  wget -q -O /tmp/miniforge.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"; rm -f /tmp/miniforge.sh
  "$CONDA_DIR/bin/conda" init bash >/dev/null
  "$CONDA_DIR/bin/conda" config --set auto_activate_base false
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"
CPU_IDX=https://download.pytorch.org/whl/cpu

# ----- env 1: TorchDistributor -----
if ! conda env list | grep -q '^bd30-tdist '; then
  log "Creating env bd30-tdist (Python 3.11)"
  conda create -y -n bd30-tdist python=3.11
fi
conda activate bd30-tdist
log "Installing packages into bd30-tdist"
pip install -q --index-url $CPU_IDX torch torchvision
pip install -q "pyspark[ml]==3.5.10" pycocotools opencv-python-headless onnx onnxruntime openvino \
  pandas matplotlib psutil pyarrow tqdm jupyterlab ipykernel
conda env config vars set -n bd30-tdist JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
  SPARK_HOME=/opt/spark PYSPARK_PYTHON="$CONDA_DIR/envs/bd30-tdist/bin/python" \
  PYSPARK_DRIVER_PYTHON="$CONDA_DIR/envs/bd30-tdist/bin/python" >/dev/null
python -m ipykernel install --user --name bd30-tdist --display-name "BD30 TorchDistributor" >/dev/null
conda deactivate

# ----- env 2: BigDL -----
if ! conda env list | grep -q '^bd30-bigdl '; then
  log "Creating env bd30-bigdl (Python 3.9)"
  conda create -y -n bd30-bigdl python=3.9
fi
conda activate bd30-bigdl
log "Installing packages into bd30-bigdl"
pip install -q --index-url $CPU_IDX torch==1.13.1 torchvision==0.14.1
pip install -q "bigdl-orca-spark3==2.4.0" "numpy<1.24" "pandas<2" pycocotools "opencv-python-headless<4.9" \
  psutil tqdm matplotlib cloudpickle ipykernel
# jep lets BigDL's native "bigdl" backend run PyTorch inside the Spark JVM (optional)
JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64 pip install -q jep==3.9.0 || echo "!! jep build failed - BigDL 'spark' backend still works"
PYSPARK_DIR=$(python -c "import pyspark,os;print(os.path.dirname(pyspark.__file__))")
conda env config vars set -n bd30-bigdl JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64 \
  SPARK_HOME="$PYSPARK_DIR" PYSPARK_PYTHON="$CONDA_DIR/envs/bd30-bigdl/bin/python" \
  PYSPARK_DRIVER_PYTHON="$CONDA_DIR/envs/bd30-bigdl/bin/python" >/dev/null
python -m ipykernel install --user --name bd30-bigdl --display-name "BD30 BigDL" >/dev/null
conda deactivate

# ----- YOLACT source (the base paper's model) -----
mkdir -p "$HOME/bd30_data"
if [ ! -d "$PROJ/third_party/yolact" ]; then
  log "Cloning YOLACT"
  git clone -q --depth 1 https://github.com/dbolya/yolact.git "$PROJ/third_party/yolact"
fi

log "BD-30 environment ready.
   conda activate bd30-tdist   -> python $PROJ/smoke_tests/smoke_torchdistributor.py
   conda activate bd30-bigdl   -> python $PROJ/smoke_tests/smoke_bigdl.py"
