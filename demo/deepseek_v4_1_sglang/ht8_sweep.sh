#!/bin/bash
# Does a sparse_attn task's time follow its KEY count? Window layers (L0, L1) run the window as one 128-key
# task at HT=4 (2 CTAs, HL=4). At HT=8 the same window splits into two 64-key tasks (WINDOW64, 2 CTAs, HL=8):
# same total work, half the keys and twice the heads per task. If the span falls, the per-task cost is the
# key count (a dependent chain) and splitting keys further is the lever; if it does not, keys are not it.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/ht8.log
rm -f $LOG
for arm in A B C; do
  bash wait_window.sh >> $LOG 2>&1
  case $arm in
    A) export HT=4; unset DSV41_SA_WINDOW64 ;;
    B) export HT=8; unset DSV41_SA_WINDOW64 ;;
    C) export HT=8; export DSV41_SA_WINDOW64=1 ;;
  esac
  [ "$arm" = "C" ] || export DSV41_SA_WINDOW64=0
  DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=ht8$arm \
    E2E_ARGS="--task-times /tmp/ht8$arm.json" bash run_e2e40.sh > /tmp/ht8$arm.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_ht8$arm.* | head -1)
  {
    echo "ARM=$arm HT=$HT WINDOW64=$DSV41_SA_WINDOW64 $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    grep -oE "sparse_attn#[0-9]+.: \[[0-9, ]+\]" $D/run.log | sort -u | head -2
  } >> $LOG
done
echo HT8DONE >> $LOG
