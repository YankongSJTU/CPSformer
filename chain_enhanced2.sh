#!/bin/bash
# chain_enhanced2.sh — v2: 文件计数触发（v1 的 pgrep 在换批空档误判导致训练提前崩溃）
# 等待 uni2_cellfeats 满 21817 个文件且无提取进程，才启动 Enhanced 训练。
# 保护：若计数停滞 ≥60 分钟且提取进程已消失，写 ENH-CHAIN-STALL 标记并退出（不启动训练）。
cd /export/home/kongyan/project/cellformer2/revision
TARGET=21817
last_n=0; stall=0
while true; do
  n=$(ls uni2_cellfeats | wc -l)
  if [ "$n" -ge "$TARGET" ] && ! pgrep -f 'extract_uni2_cellf[e]ats' >/dev/null; then
    break
  fi
  if [ "$n" -le "$last_n" ]; then stall=$((stall+1)); else stall=0; fi
  last_n=$n
  if [ "$stall" -ge 12 ] && ! pgrep -f 'extract_uni2_cellf[e]ats' >/dev/null; then
    echo "ENH-CHAIN-STALL: count stuck at $n (target $TARGET), extractors gone -- NOT launching training. $(date)"
    exit 1
  fi
  echo "waiting: $n/$TARGET ($(date +%m-%d\ %H:%M))"
  sleep 300
done
echo "cache complete: $(ls uni2_cellfeats | wc -l)/$TARGET files; launching enhanced training on GPU1 ($(date))"
CUDA_VISIBLE_DEVICES=1 nohup ../python_wrapper.sh train_enhanced.py --gpu 1 > logs_enh_train2.out 2>&1 < /dev/null &
disown
echo "ENH-TRAIN-LAUNCHED $(date)"
