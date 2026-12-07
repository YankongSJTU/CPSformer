#!/bin/bash
# run_fm_extract.sh — sequential FM feature extraction for the canonical eval
# GPU pinned via shell-level CUDA_VISIBLE_DEVICES (shares GPU 7 with sage training)
cd /export/home/kongyan/project/cellformer2/revision
PY=../python_wrapper.sh

for M in UNI2 GIGAPATH CONCH TITAN CHIEF ResNet50; do
  echo "===== $M ====="
  CUDA_VISIBLE_DEVICES=7 $PY eval_suite.py --kind fm --name $M --gpu 7 \
      --tasks taskB,taskD,task5,task3 >> logs_fm_extract.out 2>&1
done
echo "ALL FM EXTRACTION DONE" >> logs_fm_extract.out
