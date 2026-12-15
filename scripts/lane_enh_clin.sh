#!/bin/bash
# lane_enh_clin.sh — multi-GPU NFS-queue worker for extract_enh_clinical.py.
#
# Builds the UNI2 cell-crop clinical feature libraries (five encoders in one UNI2 pass):
#   Phase A  (max_cells=100)  all 22 cohorts          -> features_<model>/<COHORT>.cps_feature.csv
#   Phase B  (max_cells=2500) COAD / READ / BRCA      -> features_<model>_fullcells/...  (cap check)
# Lanes on different nodes share queue_enh_clin/pending.txt (lines "A:COHORT" or "B:COHORT");
# the claim is a mkdir, which is atomic on NFS.  A cohort is done only when the extractor
# exited 0 and all five output CSVs exist and are non-empty; otherwise it is retried with a
# smaller UNI2 chunk (shared cards) and finally parked in failed_<tag>.
#
# usage: GPU=<idx> NODE=<name> [UNI2_BATCH=96] [WORKERS=8] [PYTHON="python scripts/extract_enh_clinical.py"]
#        setsid nohup bash scripts/lane_enh_clin.sh > /dev/null 2>&1 < /dev/null &
R=${WORK_DIR:-$(pwd)}
Q=$R/queue_enh_clin
NEW=${CPS_FEATURE_ROOT:-/export/home/kongyan/project/newcellformer}
GPU=${GPU:?set GPU}
NODE=${NODE:?set NODE}
UNI2_BATCH=${UNI2_BATCH:-96}
WORKERS=${WORKERS:-8}
PYTHON=${PYTHON:-python scripts/extract_enh_clinical.py}

cd "$R" || exit 1
mkdir -p "$Q"
LOG="$R/logs_enh_clin_${NODE}_gpu${GPU}.out"

echo "LANE_START node=$NODE gpu=$GPU uni2_batch=$UNI2_BATCH workers=$WORKERS $(date)" >> "$LOG"

while true; do
  ITEM=""
  for line in $(grep -v '^[[:space:]]*#' "$Q/pending.txt" 2>/dev/null | grep -v '^[[:space:]]*$'); do
    tag="${line//:/_}"
    { [ -d "$Q/done_$tag" ] || [ -d "$Q/failed_$tag" ]; } && continue
    if mkdir "$Q/claim_$tag" 2>/dev/null; then
      echo "${NODE}_gpu${GPU} $$ $(date)" > "$Q/claim_$tag/owner"
      ITEM="$line"
      break
    fi
  done

  if [ -z "$ITEM" ]; then
    echo "LANE_DONE nothing left to claim $(date)" >> "$LOG"
    exit 0
  fi

  phase="${ITEM%%:*}"
  cohort="${ITEM#*:}"
  tag="${phase}_${cohort}"

  if [ "$phase" = "A" ]; then
    MAXC=100; SUFFIX=""; BATCH=64; SAVEEV=64
  else
    MAXC=2500; SUFFIX="_fullcells"; BATCH=32; SAVEEV=32
  fi

  JLOG="$R/logs_enh_clin_${tag}.out"
  echo "CLAIMED $ITEM (max_cells=$MAXC suffix='$SUFFIX') $(date)" >> "$LOG"

  ok=0
  ub=$UNI2_BATCH
  for attempt in 1 2 3 4 5; do
    echo "=== START $ITEM attempt=$attempt node=$NODE gpu=$GPU ub=$ub $(date) ===" >> "$JLOG"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON \
      --cohorts "$cohort" \
      --max_cells "$MAXC" \
      --suffix "$SUFFIX" \
      --batch "$BATCH" \
      --uni2_batch "$ub" \
      --save_every "$SAVEEV" \
      --workers "$WORKERS" >> "$JLOG" 2>&1
    rc=$?

    # exit 0 and all 5 output CSVs exist and are non-empty
    all_ok=1
    for m in cpsformer_enh cpsformer_enh_app_only cpsformer_enh_pure_sac cpsformer_enh_no_cls cellmean_uni2; do
      f="$NEW/features_${m}${SUFFIX}/${cohort}.cps_feature.csv"
      [ -s "$f" ] || all_ok=0
    done
    echo "=== END $ITEM attempt=$attempt rc=$rc all_ok=$all_ok $(date) ===" >> "$JLOG"

    if [ "$rc" = 0 ] && [ "$all_ok" = 1 ]; then
      ok=1
      break
    fi
    # step the UNI2 chunk down on OOM / shared-GPU contention
    if [ "$ub" -gt 64 ]; then
      ub=64
    elif [ "$ub" -gt 48 ]; then
      ub=48
    fi
    sleep 60
  done

  if [ "$ok" = 1 ]; then
    mv "$Q/claim_$tag" "$Q/done_$tag"
    echo "FINISHED $ITEM $(date)" >> "$LOG"
  else
    mv "$Q/claim_$tag" "$Q/failed_$tag"
    echo "FAILED $ITEM after 5 attempts $(date)" >> "$LOG"
  fi
done
