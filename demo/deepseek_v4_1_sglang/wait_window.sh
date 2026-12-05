#!/bin/bash
# Wait out the hourly window that is not ours: another job runs at every hour :00 and :01 on this host, and a
# measurement that overlaps it is not comparable to one that does not. Measured today: two punch-mark runs that
# overlapped 02:00 read mean step 9.8 ms and 12.4 ms where the same build reads 2.79 ms.
#
# Usage:  bash wait_window.sh [extra seconds after :01]
# or:     source wait_window.sh && guard
# Prints how long it waited. A run started at :59 costs up to two minutes; that is cheaper than a void experiment.
set -u
EXTRA=${1:-20}
now=$(date +%M:%S)
m=${now%%:*}
s=${now##*:}
if [ "$m" = "00" ] || [ "$m" = "01" ]; then
  wait=$(( (61 - 10#$m) * 60 - 10#$s + EXTRA ))
  echo "wait_window: at $(date +%H:%M:%S), sleeping ${wait}s past :02"
  sleep "$wait"
  echo "wait_window: clear at $(date +%H:%M:%S)"
else
  # a run of ~130 s starting now must not reach the next :00
  left=$(( (60 - 10#$m) * 60 - 10#$s ))
  if [ "$left" -lt 190 ]; then
    wait=$(( left + 61 + EXTRA ))
    echo "wait_window: $(date +%H:%M:%S), ${left}s to the hour (a run needs 190): sleeping ${wait}s"
    sleep "$wait"
    echo "wait_window: clear at $(date +%H:%M:%S)"
  else
    echo "wait_window: clear at $(date +%H:%M:%S) (${left}s to the hour)"
  fi
fi
