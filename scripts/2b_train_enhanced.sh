#!/bin/bash
# 2b_train_enhanced.sh — Enhanced backbone (CPSformer-E): UNI2 cell-feature
# cache -> graph pre-training. Identical objective/schedule family as 2_train.sh
# except batch 48 / 60 epochs (node features are precomputed, so epochs are cheap).
# GPU selection MUST be via shell CUDA_VISIBLE_DEVICES (see README integrity notes).
set -e
PY=${PY:-python}
GPUS=${GPUS:-"0 1 2"}          # GPUs used in parallel for the one-off cache

# 1) one-off UNI2 cell-crop cache (~8.67M crops; fp16; ~0.5 A800-day total)
N=$(printf '%s' "$GPUS" | wc -w)
i=0
for G in $GPUS; do
  CUDA_VISIBLE_DEVICES=$G $PY extract_uni2_cellfeats.py --shard $i/$N --name c$i &
  i=$((i+1))
done
wait

# 2) Enhanced training (auto-resumes from last_model.pth)
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY train_enhanced.py --gpu ${GPU:-0}
