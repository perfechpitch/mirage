#!/bin/bash
# Wait for this host's GPUs to be free of another tenant's compute, then measure the two
# MoE rows at TP8 x EP2, bs1 and stop.
#
#   nohup demo/deepseek_v4_1_mega_perf/wait_quiet.sh [--poll 60] [--need 2] &
#
# The MoE rows are the ones that need this: they are CTA-resident and latency-bound, so
# another process holding 100 % of every SM costs them a factor, while the attention and
# LM-head rows read the same within 0.2 % either way. A quiet host is therefore the only
# way those two rows produce a microsecond rather than a did-it-build signal.
#
# "Quiet" means: no compute process owned by a user other than this one, on any visible
# GPU, for --need consecutive polls. HBM bandwidth is *not* the criterion — this host
# reads 6.3 of 8 TB/s even while its SMs are saturated, because the other job is
# compute-bound, and a bandwidth-only check would call a fully occupied host quiet.
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
POLL=${POLL:-60}
NEED=${NEED:-2}
ME=$(id -un)
LOG=${LOG:-$HERE/../../runs/mega_perf/wait_quiet.log}
mkdir -p "$(dirname "$LOG")"

stamp() { date '+%Y-%m-%dT%H:%M:%S%z'; }

# PIDs of compute processes on any GPU owned by someone else. Empty output means quiet.
foreign() {
    local pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
    for p in $pids; do
        [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$ME" ] || echo "$p"
    done
}

quiet=0
while :; do
    others=$(foreign)
    if [ -z "$others" ]; then
        quiet=$((quiet + 1))
        echo "$(stamp) poll: no foreign compute ($quiet/$NEED)"
    else
        quiet=0
        who=$(for p in $others; do
            ps -o user=,etime= -p "$p" 2>/dev/null | tail -1 | tr -s ' '
        done | paste -sd'; ')
        echo "$(stamp) poll: $(echo "$others" | wc -l) foreign process(es): $who"
    fi
    [ "$quiet" -ge "$NEED" ] && break
    sleep "$POLL"
done

echo "$(stamp) quiet: running the MoE rows"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7} \
    "$HERE/suite_bs1.sh" routed_moe moe_chain 2>&1 | tee "$HERE/../../runs/mega_perf/quiet_moe.log"
echo "$(stamp) done rc=$?"
