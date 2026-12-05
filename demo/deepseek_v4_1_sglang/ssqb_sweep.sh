#!/bin/bash
# 13.ar.92: HC_SSQ_BATCH, the sum of squares' 10 loads in flight. Alternating 0 1 1 0, 40 layers, 20 reps, with the
# marks on so the task-times dumps also give entry -> ssq-done (HC_STAMP0=0, HC_STAMP1=1).
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/ssqb.log
: > $LOG
i=0
for V in 0 1 1 0; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=20 TAG=ssqb$i \
    EXTRA="-DHC_SSQ_BATCH=$V -DHC_STAMP0=0 -DHC_STAMP1=1" \
    E2E_ARGS="--task-times /tmp/ssqb$i.json" bash run_e2e40.sh > /tmp/ssqb$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_ssqb$i.* | head -1)
  {
    echo "ARM=$i HC_SSQ_BATCH=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    grep -oE "median step [0-9.]+ us" $D/run.log | tail -1
    python3 /tmp/hc_phase.py /tmp/ssqb$i.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
done
echo SSQBDONE >> $LOG
