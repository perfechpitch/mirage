#!/bin/bash
# 13.ar.96 gate: the shipped default (IT_NO_DRY = (T == 1)), no EXTRA flags, 40 layers, three runs.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/gate96.log
: > $LOG
for i in 1 2 3; do
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 LAYERS=40 REPS=12 TAG=g$i bash run_e2e40.sh > /tmp/g$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_g$i.* | head -1)
  {
    echo "RUN=$i $D"
    grep -oE "median step [0-9.]+ us|min [0-9.]+|p10 [0-9.]+|p90 [0-9.]+|[0-9]+ nodes" $D/run.log | tail -6 | tr "\n" " "
    echo
    python3 cmp_logits_final.py $D/dump/logits.bin
    n=0; d=0
    for f in /opt/dlami/nvme/saboxu/runs/e2e40_c0.h7Yz4v/dump/*.bin; do
      b=$(basename $f)
      if [ -f $D/dump/$b ]; then n=$((n+1)); cmp -s $f $D/dump/$b || d=$((d+1)); fi
    done
    echo "dump vs the full-dry default: compared $n differing $d"
  } >> $LOG 2>&1
done
echo GATE96DONE >> $LOG
