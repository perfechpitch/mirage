#!/bin/bash
# Node-level nsys of the shipped 40-layer plan. Same environment as run_e2e40.sh; the only
# differences are the nsys wrapper (per-node graph records) and the trailing analysis.
set -uo pipefail
ROOT=/opt/dlami/nvme/saboxu
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=$ROOT/venvs/sglang/bin
export PATH=$VENV:/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=$ROOT/venvs/mirage/lib/python3.12/site-packages/z3/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD/boot
export MIRAGE_STATIC_BUILD_CACHE=$ROOT/static_cache_hop_a MIRAGE_STATIC_JOBS=${JOBS:-4}
export DSV41_E2E_FUSE=${FUSE:-0} DSV41_E2E_GRAPH=1 DSV41_E2E_HOP=0
export DSV41_MEGA_GRAPH_SLOTS=${GSLOTS:-1} DSV41_MEGA_PROJECTION_SLOTS=${PROJ:-0} DSV41_MEGA_HOP_B_SPLIT=${HOPB:-0}
export DSV41_MEGA_XLAYER_PDL=${XL:-0}
export DSV41_MEGA_FUSE_CHAIN=0 DSV41_SA_MEGA_DSM=0 DSV41_SA_MEGA_NATIVE_KV=${NKV:-1}
export DSV41_MEGA_PARITY_WIP=1 DSV41_GRAPH_PDL=${GPDL:-1}
export DSV41_STATIC_TPB=1 DSV41_E2E_EG_ASYNC=1 STATIC_RING_STAGES_T16=${RING:-6}
export DSV41_STATIC_FLAGS="-DSTATIC_RING_STAGES_T16=${RING:-6} ${EXTRA:-}"
export DSV41_E2E_TEARDOWN_S=30 DSV41_HEAD_FP8=0 DSV41_MOE_XQ_Y=1
export DSV41_E2E_SIG=0
OUT=$(mktemp -d $ROOT/runs/nsys40_${TAG:-a}.XXXXXX)
printf 'nsys40%s: %s\n' "${TAG:-a}" "$OUT"
cd "$OUT"
timeout -k 30s 3000s nsys profile -o prof --force-overwrite true \
  --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  "$VENV/torchrun" --nnodes=1 --nproc_per_node=8 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
  "$OLDPWD/e2e_decode.py" --checkpoint "$ROOT/models/DeepSeek-V4.1-Flash-1017" --row 0 --pos 31906 \
  --layers ${LAYERS:-40} --inputs-dir /tmp/dec_ref2 --reps ${REPS:-2} --warmup 0 --pdl 0 \
  --flush-l2-mb 0 --out "$OUT" \
  > "$OUT/run.log" 2>&1
printf 'rc=%d\n' $?
grep -hE "median step|Traceback|SystemExit" "$OUT/run.log" | tail -4
nsys stats --report cuda_gpu_kern_sum --format csv "$OUT/prof.nsys-rep" > "$OUT/kern.csv" 2>/dev/null
printf 'sqlite: %s\n' "$OUT/prof.sqlite"
