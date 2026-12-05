#!/bin/bash
# HT4 vs HT8 on the shipped build (no timing), paired and alternating. At HT=4 the window layer's sparse_attn is
# 2 CTAs of 128 keys x 4 heads and ends ~4.9 us after the last GEMM, so it sets the span; at HT=8 it is 2 CTAs of
# 64 keys x 8 heads and ends inside the GEMMs' window. Whether that is worth the head split is the question.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/ht48.log
rm -f $LOG
i=0
for V in 4 8 8 4 4 8; do
  i=$((i + 1))
  bash wait_window.sh >> $LOG 2>&1
  HT=$V LAYERS=40 REPS=20 TAG=h$i bash run_e2e40.sh > /tmp/h$i.out 2>&1
  D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_h$i.* | head -1)
  {
    echo "HT=$V $D"
    grep -oE "mean step [0-9.]+ us" $D/run.log | tail -1
    grep -oE "median step [0-9.]+ us = [0-9.]+ ms\s+\(min [0-9.]+, p10 [0-9.]+, p90 [0-9.]+\)" $D/run.log | tail -1
    grep -oE "sparse_attn#[0-9]+.: \[[0-9, ]+\]" $D/run.log | sort -u | head -1
  } >> $LOG
done
echo H48DONE >> $LOG
