#!/bin/bash
# 2_train.sh — pre-train the main model and all controlled variants
# GPU selection MUST be via shell CUDA_VISIBLE_DEVICES (see README integrity notes)
set -e
PY=${PY:-python}
EPOCHS=${EPOCHS:-100}
for V in full_v2 k1_only k2_only full_v2_noew coord_only random_init gcn sage; do
  G=$(( ${VList[$V]:-0} ))
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY train_variant.py --variant $V --gpu ${GPU:-0} \
      --batch_size 32 --num_workers 5 --epoch_count $EPOCHS
done
