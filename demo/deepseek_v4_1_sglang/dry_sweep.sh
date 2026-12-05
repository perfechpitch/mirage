#!/bin/bash
# 13.ar.96: indexer_topk's dry pass walks all n stand-in keys (25.8 us) to save 5.1 us of cold code in the real
# pass. Three arms, Latin square c0 n0 d0 d0 n0 c0: c0 = full dry (today), n0 = no dry, d0 = dry bounded to 2048
# keys (every loop body once). p0 in 13.ar.95 showed +100 us on this node costs +100 us of step per layer, so the
# node's duration is on the chain and this is worth what it saves.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/dry.log
: > $LOG
run() { # tag extra
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=10 TAG=$1 \
    EXTRA="-DIT_STAMP0=1 -DIT_STAMP1=5 $2" E2E_ARGS="--task-times /tmp/dry_$1.json" \
    bash run_e2e40.sh > /tmp/dry_$1.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_$1.* | head -1)
  {
    echo "ARM $1 [$2] $D"
    grep -oE "median step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "p10 [0-9.]+" $D/run.log | tail -1
    python3 /tmp/itk_bracket.py /tmp/dry_$1.json
  } >> $LOG 2>&1
  python3 cmp_logits_final.py $D/dump/logits.bin >> $LOG 2>&1
}
run c0 ""
run n0 "-DIT_NO_DRY=1"
run d0 "-DIT_DRY_N=2048"
run d1 "-DIT_DRY_N=2048"
run n1 "-DIT_NO_DRY=1"
run c1 ""
echo DRYDONE >> $LOG
