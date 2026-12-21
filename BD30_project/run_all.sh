#!/usr/bin/env bash
# Review-1 experiment matrix on the COCO road-scene subset (1000 train / 200 val).
# Skips runs whose result JSON already exists (safe to re-run after an interruption).
# Same model, data, global batch (8), LR (0.02), seed (30) and 8 total CPU threads for every run.
#   bash run_all.sh [epochs]
cd "$(dirname "$0")"
E=${1:-3}
L=~/bd30_results/logs; mkdir -p "$L"
run(){ name=$1; shift
  if [ -f ~/bd30_results/$name.json ]; then echo "$(date '+%F %T') SKIP  $name (result exists)"; return; fi
  echo "$(date '+%F %T') START $name"; "$@" > "$L/$name.log" 2>&1; echo "$(date '+%F %T') END   $name exit=$?"; }
run single      bash run_in_env.sh bd30-tdist python src/train_tdist.py --workers 1 --no-spark --epochs $E
run tdist_w2    bash run_in_env.sh bd30-tdist python src/train_tdist.py --workers 2 --epochs $E
run bigdl_w2    bash run_in_env.sh bd30-bigdl python src/train_bigdl.py --workers 2 --epochs $E
run tdist_w4    bash run_in_env.sh bd30-tdist python src/train_tdist.py --workers 4 --epochs $E
run bigdl_w4    bash run_in_env.sh bd30-bigdl python src/train_bigdl.py --workers 4 --epochs $E
run tdist_w4_aware bash run_in_env.sh bd30-tdist python src/train_tdist.py --workers 4 --partition aware --epochs $E
run partition_analysis bash run_in_env.sh bd30-tdist python src/partition_analysis.py
echo "ALL DONE"
