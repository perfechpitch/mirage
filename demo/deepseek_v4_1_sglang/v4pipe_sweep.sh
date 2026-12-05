#!/bin/bash
# 13.ar.91: SA_V4_PIPE, the V4 reader's rows' loads batched. Arms alternate 0 1 1 0, timing build on both sides so the
# task-times dumps also show the prologue (SA_STAMP0=47 is after the pair's stage, SA_MARK(0) after its dequant).
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/v4pipe.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=v4p$i \
    EXTRA="-DSA_V4_PIPE=$V -DSA_STAMP0=0 -DSA_STAMP1=1" \
    E2E_ARGS="--task-times /tmp/v4p$i.json" bash run_e2e40.sh > /tmp/v4p$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_v4p$i.* | head -1)
  {
    echo "ARM=$i SA_V4_PIPE=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    grep -oE "median step [0-9.]+ us" $D/run.log | tail -1
  } >> $LOG
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo V4PDONE >> $LOG
