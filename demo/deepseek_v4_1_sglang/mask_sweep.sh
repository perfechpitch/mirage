#!/bin/bash
# 13.ar.94: IT_MASK, compaction in one vectorized pass + bitmask emission. Alternating 0 1 1 0, 40 layers.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/mask.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=12 TAG=mk$i \
    EXTRA="-DIT_MASK=$V" E2E_ARGS="--task-times /tmp/mk$i.json" \
    bash run_e2e40.sh > /tmp/mk$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_mk$i.* | head -1)
  {
    echo "ARM=$i IT_MASK=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    python3 /tmp/itk_dur.py /tmp/mk$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo MASKDONE >> $LOG
