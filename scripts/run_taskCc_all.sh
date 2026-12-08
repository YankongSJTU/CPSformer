#!/bin/bash
# run_taskCc_all.sh — taskC_cptac hard-negative eval for all models.
# GPU0: CPSformer_enh + CPSformer (distilled); GPU1: 5 FM baselines.
cd /export/home/kongyan/project/cellformer2/revision
LOG=logs_taskCc_eval.out
echo "=== taskC_cptac eval queue start $(date) ===" >> $LOG

( export CUDA_VISIBLE_DEVICES=0
  ../python_wrapper.sh eval_suite.py --kind enh --ckpt ./checkpoints_revision/full_v2_enh/best_model.pth --name CPSformer_enh --gpu 0 --tasks taskC_cptac >> $LOG 2>&1
  ../python_wrapper.sh eval_suite.py --kind v2 --ckpt ./checkpoints_revision/full_v2/best_model.pth --name CPSformer_full_v2 --gpu 0 --tasks taskC_cptac >> $LOG 2>&1
  echo "GPU0 queue done $(date)" >> $LOG ) &

( export CUDA_VISIBLE_DEVICES=1
  for M in UNI2 GIGAPATH ResNet50 CONCH TITAN; do
    ../python_wrapper.sh eval_suite.py --kind fm --name $M --gpu 1 --tasks taskC_cptac >> $LOG 2>&1
  done
  echo "GPU1 queue done $(date)" >> $LOG ) &

wait
../python_wrapper.sh metrics_suite.py >> $LOG 2>&1
echo "=== taskC_cptac ALL DONE $(date) ===" >> $LOG
