#!/bin/bash
# Every mega DSV4.1 bench at DeepSeek-V4.1-Flash, bs1 (verify 6 rows) shapes, in one pass.
# Each row is the bench's own documented invocation with this model's widths filled in;
# see README.md for where each width comes from.
#
#   CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/suite_bs1.sh [--topo tp4] [bench ...]
#
# --topo defaults to tp8, the arm this branch measures: attention TP8, MoE TP4 x EP2 over
# two trays (benchmark/ab_serve.sh AB_TOPO=tp8). tp4 is kept as the other column.
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=$HERE/run_bench.sh

TOPO=tp8
if [ "${1:-}" = --topo ]; then
    TOPO=${2:?--topo needs tp4 or tp8}
    shift 2
fi

# key | script | tp4 args | tp8 args | extra env
#
# tp4: 16 attention heads/rank, 384 local experts, shared 576, lm head 32320, world 4
# tp8:  8 attention heads/rank, 192 local experts (EP2), shared 288, lm head 16160, world 8
#
# Extra env splits the suite in two, and the split is not a choice: a row runs on the
# stub when it measures mega's own kernels, and needs the framework when the number it
# prints is a delta against SGLang's stock kernel for the same op (shared_fold's router
# GEMM, index_chain's and reindex's stock arms, tp8_attn's wo_a arm, moe_chain_side's
# shared-expert activation) or when it initialises parallel_state (boundary, markov,
# draft_tail). README.md has the per-row reason.
benches() {
    cat <<'TABLE'
routed_moe|bench_deepseek_v41_routed_moe.py|--local-experts 384 --distinct 16 20 24 28 32 --variants clc pipe_clc --side 0 --repeats 5|--local-experts 192 --offset 0 --distinct 16 20 24 28 32 --variants clc pipe_clc --side 0 --repeats 5|
moe_chain|bench_deepseek_v41_moe_chain.py|--local-experts 384 --router replica --side 0 --repeats 6|--local-experts 192 --offset 0 --router replica --shared-n 288 --side 0 --repeats 6|
moe_chain_side|bench_deepseek_v41_moe_chain.py|--local-experts 384 --router replica --side 1 --repeats 6|--local-experts 192 --offset 0 --router replica --shared-n 288 --side 1 --repeats 6|MEGA_PERF_ALLOW_FRAMEWORK=1
shared_fold|bench_deepseek_v41_shared_fold.py|--rows 6 --layers 39 --inter 576 --repeats 6|--rows 6 --layers 39 --inter 288 --repeats 6|MEGA_PERF_ALLOW_FRAMEWORK=1
attn_half|bench_deepseek_v41_attn_half.py|--heads 16 --rows 6 --ctx 8192,250000 --kind reuse,index --layers 40 --arms base,cluster --repeats 5|--heads 8 --rows 6 --ctx 8192,250000 --kind reuse,index --layers 40 --arms base,cluster --repeats 5|
tp8_attn|bench_deepseek_v41_tp8_attn.py|--rows 6|--rows 1,6,12,24|MEGA_PERF_ALLOW_FRAMEWORK=1
index_chain|bench_deepseek_v41_index_chain.py|--heads 16 --rows 6 --ctx 65536 --repeats 7|--heads 8 --rows 6 --ctx 65536 --repeats 7|MEGA_PERF_ALLOW_FRAMEWORK=1
q_cluster|bench_deepseek_v41_q_cluster.py|--rows 1,6,8|--rows 1,6,8|
core_lean|bench_deepseek_v41_core_lean.py|--rows 6 --layers 30 --repeats 21 --extra-tokens 2048|--rows 6 --layers 30 --repeats 21 --extra-tokens 1024|
lm_head|bench_deepseek_v41_lm_head.py|--n 32320 --rows 6,5|--n 16160 --rows 6,5|
boundary|bench_deepseek_v41_boundary_levers.py|--rows 6 --repeats 5|--rows 6 --repeats 5|MEGA_PERF_ALLOW_FRAMEWORK=1
markov|bench_deepseek_v41_markov.py|--world 4 --rows 6|--world 8 --rows 6|MEGA_PERF_ALLOW_FRAMEWORK=1
draft_tail|bench_deepseek_v41_draft_tail.py|--world 4 --rows 6|--world 8 --rows 6|MEGA_PERF_ALLOW_FRAMEWORK=1
reindex|bench_deepseek_v41_reindex_select.py|--rows 6|--rows 6|MEGA_PERF_ALLOW_FRAMEWORK=1
TABLE
}

field=3  # tp4
[ "$TOPO" = tp8 ] && field=4

want=${*:-}
if [ -z "$want" ]; then
    want=$(benches | cut -d'|' -f1)
fi

rc=0
for key in $want; do
    row=$(benches | grep "^$key|")
    if [ -z "$row" ]; then
        echo "unknown bench: $key (have: $(benches | cut -d'|' -f1 | paste -sd' '))" >&2
        rc=2
        continue
    fi
    script=$(echo "$row" | cut -d'|' -f2)
    args=$(echo "$row" | cut -d'|' -f$field)
    envs=$(echo "$row" | awk -F'|' '{print $5}')
    echo "=================== $key [$TOPO] ${envs:-stub}"
    # shellcheck disable=SC2086
    env $envs "$RUN" "$script" $args || { echo "!!! $key failed rc=$?" >&2; rc=1; }
done
exit $rc
