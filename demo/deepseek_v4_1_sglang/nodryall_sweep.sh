#!/bin/bash
# 13.ar.97 ceiling: every node's dry pass off. Diagnostic only -- it says how much the whole warm-up
# mechanism costs at B = 1, not which node to change. Paired 0 1 1 0, 40 layers, production build.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/nodryall.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 LAYERS=40 REPS=12 DSV41_NO_DRY_ALL=$V TAG=nd$i bash run_e2e40.sh > /tmp/nd$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_nd$i.* | head -1)
  {
    echo "ARM=$i NO_DRY_ALL=$V $D"
    grep -oE "median step [0-9.]+ us|min [0-9.]+|p10 [0-9.]+|p90 [0-9.]+|[0-9]+ nodes" $D/run.log | tail -6 | tr "\n" " "
    echo
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo NODRYALLDONE >> $LOG
