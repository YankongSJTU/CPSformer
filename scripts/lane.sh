#!/bin/bash
# _lane.sh — one training lane of the fixed-recipe retraining (--bn_eval, 30 epochs).
#
# A lane claims variants from the shared lists queue_bne/pending_V100.txt and
# pending_P100.txt (one variant per line, most urgent first; a lane reads its own
# node's list first and then the other one), trains with automatic resume, then scores
# the stress batteries and the paired mosaic.  Lanes on different nodes may share the
# lists: the claim is a mkdir, which is atomic on NFS.
#
# Two checkpoints of every variant are scored: the final-epoch one (names *_final) and
# the one with the lowest total validation loss (*_bestval).  Under this recipe the
# auxiliary type head overfits the validation split from epoch 1, so *_bestval is often
# epoch 0; both are kept until the selection rule is fixed, on validation behaviour only.
#
# A job starts only when its GPU holds no compute process and the host has at least
# MIN_MEM_GB available: one training keeps the 80 GB corpus in memory plus about 2 GB
# per batch in flight (num_workers x prefetch_factor, and 4 for the validation loader).
# Nothing is scored unless the trainer reported that every epoch completed, so a
# partially trained checkpoint cannot reach the result tables.
#
# usage: GPU=<idx> NODE=<list name, e.g. A800|P100> [MIN_MEM_GB=135] [WAIT_FOR=<file>:<string>]
#        [WORKERS=5] [PREFETCH=1] [EXTRA="<trainer flags>"] [OTHER=<second list>]
#        [SHARED=0|1 MIN_GPU_MB=<free MiB needed>] bash _lane.sh
#   SHARED=1: the card is held by other users as well (compute mode Default), so instead
#   of waiting for an empty card the lane waits for MIN_GPU_MB of free device memory.
R=${WORK_DIR:-$(pwd)}
Q=$R/queue_bne
GPU=${GPU:?set GPU}; NODE=${NODE:?set NODE}; MIN_MEM_GB=${MIN_MEM_GB:-135}
WORKERS=${WORKERS:-5}; PREFETCH=${PREFETCH:-1}; SHARED=${SHARED:-0}; MIN_GPU_MB=${MIN_GPU_MB:-0}
RECIPE=checkpoints_revision_bneval
TASKS=task3,task5,taskB,taskD,task6,taskC
cd $R || exit 1
mkdir -p $Q
LOG=logs_lane_${NODE}_gpu$GPU.out
mem_avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
gpu_free() {
  if [ "$SHARED" = 1 ]; then
    [ "$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$MIN_GPU_MB" ]
  else
    [ -z "$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader)" ]
  fi
}

score() {   # score <checkpoint file> <feat-cache name> <mosaic name> <tasks>
  CUDA_VISIBLE_DEVICES=$GPU ../python_wrapper.sh eval_suite.py --kind v2 --ckpt $CK/$1 \
      --name $2 --tasks $4 >> $L 2>&1
  echo "EVAL_EXIT=$? $2 $(date)" >> $L
  CUDA_VISIBLE_DEVICES=$GPU ../python_wrapper.sh mosaic_test.py --ckpt "$3=$CK/$1" \
      --out results_mosaic_paired_graph.csv --append >> $L 2>&1
  echo "MOSAIC_EXIT=$? $3 $(date)" >> $L
}

if [ -n "$WAIT_FOR" ]; then
  until grep -q "${WAIT_FOR#*:}" "${WAIT_FOR%%:*}" 2>/dev/null; do sleep 60; done
fi

[ "$NODE" = P100 ] && OTHER=${OTHER:-A800} || OTHER=${OTHER:-P100}     # own list first, then the other
while true; do
  V=""
  for list in $NODE $OTHER; do
    for v in $(grep -v '^#' $Q/pending_$list.txt 2>/dev/null); do
      [ -d "$Q/done_$v" ] || [ -d "$Q/failed_$v" ] && continue
      if mkdir "$Q/claim_$v" 2>/dev/null; then V=$v; break 2; fi
    done
  done
  [ -z "$V" ] && { echo "LANE_DONE nothing left to claim $(date)" >> $LOG; exit 0; }
  echo "CLAIMED $V $(date)" >> $LOG
  until gpu_free && [ "$(mem_avail)" -ge "$MIN_MEM_GB" ]; do sleep 120; done
  echo "STARTED $V mem_avail=$(mem_avail)GB workers=$WORKERS extra=$EXTRA $(date)" >> $LOG

  CK=./$RECIPE/$V
  L=logs_train_bne_$V.out
  ok=0
  for attempt in 1 2 3 4; do
    [ -f $L ] || : > $L
    echo "START attempt=$attempt $(date)" >> $L
    n0=$(wc -l < $L)
    CUDA_VISIBLE_DEVICES=$GPU ../python_wrapper.sh train_variant.py --variant $V --out_root ./$RECIPE \
        --bn_eval --epoch_count 30 --save_every 1 --num_workers $WORKERS --prefetch_factor $PREFETCH $EXTRA >> $L 2>&1
    rc=$?
    if tail -n +$((n0 + 1)) $L | tr '\r' '\n' | grep -q '^done\.'; then ok=1; fi
    echo "TRAIN_EXIT=$rc attempt=$attempt completed=$ok $(date)" >> $L
    [ $ok = 1 ] && break
    sleep 60
  done

  if [ $ok = 1 ]; then
    score last_model.pth CPSformer_bne_${V}_final bne_${V}_final $TASKS,task3_cptac,taskC_cptac
    score best_model.pth CPSformer_bne_${V}_bestval bne_${V}_bestval $TASKS
    mv $Q/claim_$V $Q/done_$V
    echo "FINISHED $V $(date)" >> $LOG
  else
    mv $Q/claim_$V $Q/failed_$V
    echo "FAILED $V: no complete training in 4 attempts $(date)" >> $LOG
  fi
done
