#!/bin/bash
# 13.ar.97: sparse_attn carries the same dry pass (SA_DRY), declared as "the tail once on stand-ins while its
# inputs are on their way". Its real input wait was measured at 1.46 us (q) and 0.03 (KV), so the pass has
# nothing to fill, and at T = 1 the SM's warm flag never gets amortised. Paired 0 1 1 0, 40 layers.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/sadry.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=12 SA_DRY=$V TAG=sd$i \
    E2E_ARGS="--task-times /tmp/sd$i.json" bash run_e2e40.sh > /tmp/sd$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_sd$i.* | head -1)
  {
    echo "ARM=$i SA_DRY=$V $D"
    grep -oE "median step [0-9.]+ us|min [0-9.]+|p10 [0-9.]+|p90 [0-9.]+|[0-9]+ nodes" $D/run.log | tail -6 | tr "\n" " "
    echo
    python3 /tmp/node_dur.py sparse_attn /tmp/sd$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo SADRYDONE >> $LOG
