#!/bin/bash
# 13.ar.99: the candidate-block select is degenerate when TOPB >= nb (nb = 1995, TOPB = 2048): it selects every
# block, so it only computes `bkeys[b] != IT_KEY_NINF`. L20 alone carries CSRC, and its tail was 13.86 us against
# 0.70 elsewhere. Paired 0 1 1 0, 40 layers, task-times on both sides to read the tail directly.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/csrc.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=12 TAG=cs$i EXTRA="-DIT_CSRC_FAST=$V" \
    E2E_ARGS="--task-times /tmp/cs$i.json" bash run_e2e40.sh > /tmp/cs$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_cs$i.* | head -1)
  {
    echo "ARM=$i IT_CSRC_FAST=$V $D"
    grep -oE "median step [0-9.]+ us|mean step [0-9.]+ us|p10 [0-9.]+|p90 [0-9.]+" $D/run.log | tail -4 | tr "\n" " "
    echo
    python3 /tmp/itk_bracket.py /tmp/cs$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo CSRC_DONE >> $LOG
