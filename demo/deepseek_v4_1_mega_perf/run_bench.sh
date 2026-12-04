#!/bin/bash
# One mega kernel bench, against the vendored copy, with the SGLang framework not loaded.
#
#   CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/run_bench.sh \
#       bench_deepseek_v41_routed_moe.py --local-experts 192 --offset 0 --distinct 32
#
# MEGA_PERF_PYTHON  interpreter (default: the venv that carries flashinfer)
# MEGA_PERF_CACHE   SGLang's kernel cache dir (default: leave it at ~/.cache/sglang, warm)
# MEGA_PERF_ROOT    where the vendored tree lives (default: this repo's third_party)
# MEGA_PERF_ALLOW_FRAMEWORK=1
#                   let the real sglang import. Only for a bench whose measured arm *is*
#                   an SGLang kernel (bench_deepseek_v41_tp8_attn.py's wo_a_g1_sglang);
#                   it is a comparison number, never a mega number.
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MEGA=${MEGA_PERF_ROOT:-$ROOT/third_party/sgl_nvidia_mega}
STUB=$ROOT/third_party/mega_sglang_stub
PY=${MEGA_PERF_PYTHON:-/opt/dlami/nvme/saboxu/venvs/sglang/bin/python}

if [ "${MEGA_PERF_ALLOW_FRAMEWORK:-0}" = 1 ]; then
    export PYTHONPATH=$MEGA${PYTHONPATH:+:$PYTHONPATH}
else
    export PYTHONPATH=$STUB:$MEGA${PYTHONPATH:+:$PYTHONPATH}
fi
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7}
# flashinfer's JIT (fp4 weight scales) shells out to ninja and nvcc; the interpreter is
# invoked by path, not through an activated venv, so its bin is not on PATH by default.
export PATH=$(dirname "$PY"):/usr/local/cuda/bin:$PATH
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/mega-perf-triton}
[ -n "${MEGA_PERF_CACHE:-}" ] && export SGLANG_CACHE_DIR=$MEGA_PERF_CACHE

bench=${1:?usage: run_bench.sh <bench script under benchmark/> [args...]}
shift

# The run is only meaningful if the stub is the sglang that resolved, and the vendored
# mega is the one that resolved. Checked before the bench allocates anything.
"$PY" - "${MEGA}" "${MEGA_PERF_ALLOW_FRAMEWORK:-0}" <<'PY' || exit 1
import sys
import sglang, sgl_nvidia_mega

mega, allow_framework = sys.argv[1], sys.argv[2] == "1"
is_stub = getattr(sglang, "MEGA_STUB", False)
if not is_stub and not allow_framework:
    sys.exit(f"refusing to run: the framework resolved, sglang={sglang.__file__}")
if not sgl_nvidia_mega.__file__.startswith(mega):
    sys.exit(f"refusing to run: mega resolved to {sgl_nvidia_mega.__file__}, not {mega}")
print(
    f"perf: sglang={sglang.__file__}"
    f"{' (stub)' if is_stub else ' (FRAMEWORK, comparison arm only)'}"
    f"  sgl_nvidia_mega={sgl_nvidia_mega.__file__}",
    flush=True,
)
PY

exec "$PY" "$MEGA/benchmark/$bench" "$@"
