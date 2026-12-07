#!/bin/bash
# run_cptac_fm.sh — CPTAC extraction for the FM baselines (clean $M handling)
cd /export/home/kongyan/project/cellformer2/revision
for M in UNI2 GIGAPATH CONCH TITAN ResNet50; do
  echo "===== $M ====="
  CUDA_VISIBLE_DEVICES=0 ../python_wrapper.sh eval_suite.py --kind fm --name "$M" --gpu 0 \
      --tasks task3_cptac >> logs_cptac_eval.out 2>&1
done
echo "CPTAC-EVAL-ALL-DONE" >> logs_cptac_eval.out
