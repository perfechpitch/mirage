#!/bin/bash
# 13.ar.93: IT_AGG, the select's histogram atomics aggregated within a warp. Alternating 0 1 1 0, 40 layers, 20 reps.
# task-times on both sides so the node's own duration is read too, not just the step.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/agg.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=agg$i \
    EXTRA="-DIT_AGG=$V" E2E_ARGS="--task-times /tmp/agg$i.json" \
    bash run_e2e40.sh > /tmp/agg$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_agg$i.* | head -1)
  {
    echo "ARM=$i IT_AGG=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    python3 /tmp/itk_dur.py /tmp/agg$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo AGGDONE >> $LOG
