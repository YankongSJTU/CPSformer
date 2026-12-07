#!/bin/bash
# run_variant_extract.sh — waits for all 8 variant trainings to finish,
# then extracts features for every variant on GPU 0 (trainings freed the GPUs).
cd /export/home/kongyan/project/cellformer2/revision
PY=../python_wrapper.sh

VARIANTS="full_v2 k1_only k2_only full_v2_noew coord_only random_init gcn sage"

echo "[$(date '+%F %T')] waiting for all variants to finish ..."
while true; do
  n=0
  for v in $VARIANTS; do
    grep -q '^done\.' logs_$v.out 2>/dev/null && n=$((n+1))
  done
  [ $n -eq 8 ] && break
  # bail out if a training died (log unchanged for 40+ min AND no 'done.')
  sleep 300
done
echo "[$(date '+%F %T')] all trainings done — extracting features"

for v in $VARIANTS; do
  echo "===== $v ====="
  CUDA_VISIBLE_DEVICES=0 $PY eval_suite.py --kind v2 \
      --ckpt ./checkpoints_revision/$v/best_model.pth \
      --name CPSformer_$v --gpu 0 \
      --tasks taskB,taskD,task5,task3 >> logs_variant_extract.out 2>&1
done
echo "[$(date '+%F %T')] ALL VARIANT EXTRACTION DONE" >> logs_variant_extract.out
