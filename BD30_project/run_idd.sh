#!/usr/bin/env bash
# BD-30 full-scale experiment on IDD, split across two laptops:
#   laptop A:  bash run_idd.sh bigdl        laptop B:  bash run_idd.sh tdist
#
# What it does (resumable: finished runs are skipped, so just run it again after a stop):
#   1. converts IDD to the COCO layout once (needs IDD_SRC=<archive or extracted folder>)
#   2. calibration: the SAME short job with BOTH frameworks + a 1-process baseline on this laptop,
#      so the two laptops' hardware can be compared and results normalised
#   3. main runs for this laptop's framework: default and partition-aware, for each worker count
#   4. copies every result JSON into results/idd/<framework>/ in the repo (commit + push it)
#
# Settings (environment variables, all optional):
#   EPOCHS=3  WORKERS="4 8"  THREADS=<all CPUs>  TRAIN_LIMIT=  VAL_LIMIT=  BASELINE=1 on tdist
#   IDD_SRC=~/Downloads/idd-segmentation.tar.gz   BD30_DATA=~/bd30_data/idd_coco
set -u
cd "$(dirname "$0")"
ROLE=${1:-}
case "$ROLE" in bigdl|tdist) ;; *) echo "usage: bash run_idd.sh bigdl|tdist"; exit 1;; esac

export BD30_DATA=${BD30_DATA:-~/bd30_data/idd_coco}
export BD30_MACHINE=${BD30_MACHINE:-$ROLE-laptop}
EPOCHS=${EPOCHS:-3}
THREADS=${THREADS:-$(nproc)}
WORKERS=${WORKERS:-"4 8"}
BASELINE=${BASELINE:-$([ "$ROLE" = tdist ] && echo 1 || echo 0)}
LIM=""; [ -n "${TRAIN_LIMIT:-}" ] && LIM="$LIM --train-limit $TRAIN_LIMIT"
[ -n "${VAL_LIMIT:-}" ] && LIM="$LIM --val-limit $VAL_LIMIT"
OUT=~/bd30_results/idd/$ROLE; CAL=$OUT/calib; LOGS=$OUT/logs
REPO_OUT=results/idd/$ROLE
mkdir -p "$CAL" "$LOGS" "$REPO_OUT/calib"
sed -i 's/\r$//' run_in_env.sh

# ---------------------------------------------------------------- 1. dataset
if [ ! -f "$BD30_DATA/instances_train2017_subset.json" ]; then
  if [ -z "${IDD_SRC:-}" ]; then
    echo "IDD not converted yet. Download 'IDD Segmentation (IDD 20k Part I)' from"
    echo "https://idd.insaan.iiit.ac.in/ (free registration), then run for example:"
    echo "  IDD_SRC=/mnt/c/Users/<you>/Downloads/idd-segmentation.tar.gz bash run_idd.sh $ROLE"
    exit 1
  fi
  echo "$(date '+%F %T') converting IDD from $IDD_SRC"
  bash run_in_env.sh bd30-tdist python data/convert_idd.py --src "$IDD_SRC" --out "$BD30_DATA" \
    2>&1 | tee "$LOGS/convert_idd.log" || exit 1
fi

TD="bash run_in_env.sh bd30-tdist python src/train_tdist.py --threads-total $THREADS"
BD="bash run_in_env.sh bd30-bigdl python src/train_bigdl.py --threads-total $THREADS"
run(){ dir=$1; name=$2; shift 2
  if [ -f "$dir/$name.json" ]; then echo "$(date '+%F %T') SKIP  $name"; return; fi
  echo "$(date '+%F %T') START $name"
  "$@" --out "$dir" > "$LOGS/$(basename "$dir")_$name.log" 2>&1
  echo "$(date '+%F %T') END   $name exit=$?"
  cp "$dir"/*.json "$REPO_OUT/$([ "$dir" = "$CAL" ] && echo calib)/" 2>/dev/null
}

echo "Machine: $(nproc) CPUs, $(free -g | awk '/Mem/{print $2}') GB RAM visible to Ubuntu; using THREADS=$THREADS WORKERS=\"$WORKERS\" EPOCHS=$EPOCHS"

# ---------------------------------------------------------------- 2. calibration (both laptops)
CL="--epochs 1 --train-limit 400 --val-limit 100"
run "$CAL" single   $TD --workers 1 --no-spark $CL
run "$CAL" tdist_w4 $TD --workers 4 $CL
run "$CAL" bigdl_w4 $BD --workers 4 $CL

# ---------------------------------------------------------------- 3. main runs
[ "$BASELINE" = 1 ] && run "$OUT" single $TD --workers 1 --no-spark --epochs $EPOCHS $LIM
for W in $WORKERS; do
  if [ "$W" -gt "$THREADS" ]; then echo "skip $W workers (only $THREADS threads)"; continue; fi
  if [ "$ROLE" = tdist ]; then
    run "$OUT" tdist_w$W       $TD --workers $W --epochs $EPOCHS $LIM
    run "$OUT" tdist_w${W}_aware $TD --workers $W --partition aware --epochs $EPOCHS $LIM
  else
    run "$OUT" bigdl_w$W       $BD --workers $W --epochs $EPOCHS $LIM
    run "$OUT" bigdl_w${W}_aware $BD --workers $W --partition aware --epochs $EPOCHS $LIM
  fi
done
echo "ALL DONE. Results are in BD30_project/$REPO_OUT - commit and push them."
