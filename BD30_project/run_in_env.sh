#!/usr/bin/env bash
# Usage: bash run_in_env.sh <conda-env> <command...>   (runs from BD30_project/)
source ~/miniforge3/etc/profile.d/conda.sh
conda activate "$1"; shift
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD/smoke_tests:${PYTHONPATH:-}"   # visible to Spark python workers too
exec "$@"
