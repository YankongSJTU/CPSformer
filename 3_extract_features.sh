#!/bin/bash
# 3_extract_features.sh — stress-test feature caches + (optionally) patient-level features
set -e
PY=${PY:-python}
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY eval_suite.py --kind v2 \
    --ckpt checkpoints_revision/full_v2/best_model.pth --name CPSformer_full_v2 --gpu ${GPU:-0} \
    --tasks task3,task5,task6,taskB,taskC,taskD
for M in UNI2 GIGAPATH CONCH TITAN ResNet50; do
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY eval_suite.py --kind fm --name $M --gpu ${GPU:-0} \
      --tasks task3,task5,task6,taskB,taskC,taskD
done
# external validation (build CPTAC set once, then extract)
# CUDA_VISIBLE_DEVICES=$GPU $PY build_cptac_stress.py --gpu $GPU
# bash run_cptac_fm.sh
