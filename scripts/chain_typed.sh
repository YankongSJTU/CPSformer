#!/bin/bash
# chain_typed.sh — wait until (a) phenotype cluster ids complete (21817 .npy)
# and (b) no eval_suite process is running, then launch typed training on GPU0.
cd /export/home/kongyan/project/cellformer2/revision
while true; do
  n=$(ls uni2_celltypes/*.npy 2>/dev/null | wc -l)
  busy=$(pgrep -fc "eval_sui[t]e" || true)
  if [ "$n" -ge 21817 ] && [ "$busy" -eq 0 ]; then
    break
  fi
  echo "waiting: types $n/21817, eval busy=$busy ($(date +%m-%d\ %H:%M))"
  sleep 300
done
echo "TYPED-TRAIN-LAUNCH $(date)"
CUDA_VISIBLE_DEVICES=0 nohup ../python_wrapper.sh train_enhanced.py --gpu 0 --typed --batch 32 > logs_typed_train.out 2>&1 < /dev/null &
disown
echo "TYPED-TRAIN-LAUNCHED $(date)"
