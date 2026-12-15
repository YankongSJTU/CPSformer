#!/bin/bash
# shard_enh_clin.sh — one row-range shard of a Phase B cohort (all nuclei, max_cells=2500),
# with retries and UNI2-chunk step-down on transient CUDA failures of a shared card.
# Several shards run on different GPUs; when all range-tagged files exist, merge them:
#   python scripts/extract_enh_clinical.py --merge_ranges --cohorts BRCA --suffix _fullcells
#
# usage: GPU=<idx> COHORT=BRCA RS=13000 RE=20500 [UB=96] [WORKERS=8] [PYTHON="python scripts/extract_enh_clinical.py"]
#        setsid nohup bash scripts/shard_enh_clin.sh > /dev/null 2>&1 < /dev/null &
R=${WORK_DIR:-$(pwd)}
NEW=${CPS_FEATURE_ROOT:-/export/home/kongyan/project/newcellformer}
GPU=${GPU:?set GPU}; COHORT=${COHORT:?set COHORT}; RS=${RS:?set RS}; RE=${RE:?set RE}
UB=${UB:-96}; WORKERS=${WORKERS:-8}
PYTHON=${PYTHON:-python scripts/extract_enh_clinical.py}
cd "$R" || exit 1
JLOG="$R/logs_enh_clin_B_${COHORT}_r${RS}-${RE}.out"
FINAL="$NEW/features_cpsformer_enh_fullcells/${COHORT}.cps_feature.csv.r${RS}-${RE}"
ub=$UB; ok=0; rc=1
for attempt in 1 2 3 4; do
  echo "=== START shard rows [$RS,$RE) attempt=$attempt host=$(hostname) gpu=$GPU ub=$ub $(date) ===" >> "$JLOG"
  CUDA_VISIBLE_DEVICES=$GPU $PYTHON \
    --cohorts "$COHORT" --max_cells 2500 --suffix _fullcells --batch 32 --save_every 32 \
    --workers "$WORKERS" --uni2_batch "$ub" --row_start "$RS" --row_end "$RE" >> "$JLOG" 2>&1
  rc=$?
  if [ "$rc" = 0 ] && [ -s "$FINAL" ]; then ok=1; break; fi
  [ "$ub" -gt 64 ] && ub=64
  sleep 30
done
echo "=== SHARD_END rows [$RS,$RE) ok=$ok rc=$rc $(date) ===" >> "$JLOG"
