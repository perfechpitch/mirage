#!/bin/bash
# QFIRST: does giving the q chain the front of the before-sparse_attn list shorten the span, which sparse_attn sets?
# Arms alternate (0 1 1 0). Timing build on both sides so the task-times dumps show where the 4 us (if any) comes from.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/qfirst.log
rm -f $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  QFIRST=$V DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=qf$i \
    E2E_ARGS="--task-times /tmp/qf$i.json" bash run_e2e40.sh > /tmp/qf$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_qf$i.* | head -1)
  {
    echo "QFIRST=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    grep -oE "median step [0-9.]+ us" $D/run.log | tail -1
  } >> $LOG
done
echo QFDONE >> $LOG
