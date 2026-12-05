#!/bin/bash
# 13.ar.90: SA_WIN_LATE, the window dequant moved past the real pass's input waits so the prefetch above it has
# lead. Measured first without it: start->SA_MARK(0) is 13.0-13.8 us of a 21 us task and SA_MARK(0) is right after
# the dequant, with SA_MARK(0)->SA_MARK(1) 0.6-1.3 us. Stamps 10 (q parts done) and 1 (after the late dequant + wait)
# bracket the moved loop.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/winlate.log
: > $LOG
for arm in A B A B; do
  seq=$(grep -c "ARM=$arm" $LOG 2>/dev/null || true)
  i=$((seq + 1))
  bash wait_window.sh >> $LOG 2>&1
  v=0; [ "$arm" = "B" ] && v=1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=wl$arm$i \
    EXTRA="-DSA_WIN_LATE=$v -DSA_STAMP0=10 -DSA_STAMP1=1" \
    E2E_ARGS="--task-times /tmp/wl$arm$i.json" bash run_e2e40.sh > /tmp/wl$arm$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_wl$arm$i.* | head -1)
  {
    echo "ARM=$arm WINLATE=$v $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    grep -oE "median step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "relRMS [0-9.]+" $D/run.log | tail -1
    grep -oE "argmax [0-9]+/[0-9]+" $D/run.log | tail -1
  } >> $LOG
done
echo WLDONE >> $LOG
