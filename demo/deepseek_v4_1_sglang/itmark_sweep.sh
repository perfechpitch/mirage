#!/bin/bash
# 13.ar.94: where indexer_topk's 49 us actually is. IT_MARK points: 1 scores ready (after cnt_wait),
# 2 keys filled, 4 after it_select, 5 after it_compact. One build per bracket.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/itmark.log
: > $LOG
# name:stamp0:stamp1
for SPEC in wait:1:2 fill:2:4 sel:4:5 comp:1:5; do
  NAME=${SPEC%%:*}; R=${SPEC#*:}; S0=${R%%:*}; S1=${R##*:}
  bash wait_window.sh >> $LOG 2>&1
  env HT=4 DSV41_STATIC_TIMING=1 LAYERS=40 REPS=10 TAG=im$NAME \
    EXTRA="-DIT_STAMP0=$S0 -DIT_STAMP1=$S1" E2E_ARGS="--task-times /tmp/im$NAME.json" \
    bash run_e2e40.sh > /tmp/im$NAME.out 2>&1
  echo "BRACKET $NAME stamp0=$S0 stamp1=$S1" >> $LOG
  python3 /tmp/itk_bracket.py /tmp/im$NAME.json >> $LOG 2>&1
done
echo IMDONE >> $LOG
