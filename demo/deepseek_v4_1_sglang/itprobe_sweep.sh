#!/bin/bash
# 13.ar.95: is indexer_topk's published work, or only its occupancy, on the step's chain?
# c0 control; n0 skips the dry pass (the wait alone); p0 delays the release+exit by 100 us/task;
# q0 delays only the exit. Stamps 1:5 so the bracket prints start->mark1, mark1->mark5, mark5->end.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/itprobe.log
: > $LOG
run() { # name extra
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=8 TAG=$1 \
    EXTRA="-DIT_STAMP0=1 -DIT_STAMP1=5 $2" E2E_ARGS="--task-times /tmp/itp_$1.json" \
    bash run_e2e40.sh > /tmp/itp_$1.out 2>&1
  echo "ARM $1 [$2]" >> $LOG
  grep -E 'median step' /tmp/itp_$1.out | tail -1 >> $LOG
  python3 /tmp/itk_bracket.py /tmp/itp_$1.json >> $LOG 2>&1
}
run c0 ""
run n0 "-DIT_NO_DRY=1"
run p0 "-DIT_SPIN_PRE_NS=100000"
run q0 "-DIT_SPIN_POST_NS=100000"
run c1 ""
echo ITPDONE >> $LOG
