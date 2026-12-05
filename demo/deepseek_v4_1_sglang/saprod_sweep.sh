#!/bin/bash
# 13.ar.97: SA_DRY=0 in the production build (no DSV41_STATIC_TIMING, which by itself costs ~290 us of p10).
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/saprod.log
: > $LOG
i=0
for V in 1 0 0 1; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 LAYERS=40 REPS=12 SA_DRY=$V TAG=sp$i bash run_e2e40.sh > /tmp/sp$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_sp$i.* | head -1)
  {
    echo "ARM=$i SA_DRY=$V $D"
    grep -oE "median step [0-9.]+ us|min [0-9.]+|p10 [0-9.]+|p90 [0-9.]+|[0-9]+ nodes" $D/run.log | tail -6 | tr "\n" " "
    echo
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo SAPRODDONE >> $LOG
