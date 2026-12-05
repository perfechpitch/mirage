#!/bin/bash
# 13.ar.100: L20's candidate-block mask computed from `keys` directly, skipping bkeys, the clear and two
# barriers. IT_CSRC_FAST=1 with the bkeys-free path against the intact select. Paired 0 1 1 0, 40 layers.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/cs2.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=12 TAG=ct$i EXTRA="-DIT_CSRC_FAST=$V" \
    E2E_ARGS="--task-times /tmp/ct$i.json" bash run_e2e40.sh > /tmp/ct$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_ct$i.* | head -1)
  {
    echo "ARM=$i IT_CSRC_FAST=$V $D"
    grep -oE "median step [0-9.]+ us|mean step [0-9.]+ us|p10 [0-9.]+|p90 [0-9.]+" $D/run.log | tail -4 | tr "\n" " "
    echo
    python3 /tmp/itk_bracket.py /tmp/ct$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo CS2DONE >> $LOG
