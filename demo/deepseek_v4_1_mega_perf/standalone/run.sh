#!/bin/bash
# One standalone script, with the two environment facts it needs already set.
#
#   demo/deepseek_v4_1_mega_perf/standalone/run.sh seam.py [args...]
#
# The standalone path imports SGLang as a library (the model class, the DSV4
# attention backend, the KV pools) and none of SGLang's serving framework. That
# needs three things the shell does not give by default:
#
#   PYTHONPATH  the vendored mega tree, for the step functions
#   PATH        the interpreter's bin, because SGLang's and flashinfer's JIT
#               shell out to `ninja`, and nvcc's bin
#   one GPU     the harness is single-rank; the rank is chosen by the caller
set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
PY=${MEGA_PERF_PYTHON:-/opt/dlami/nvme/saboxu/venvs/sglang/bin/python}

export PYTHONPATH=${MEGA_PERF_ROOT:-$ROOT/third_party/sgl_nvidia_mega}${PYTHONPATH:+:$PYTHONPATH}
export PATH=$(dirname "$PY"):/usr/local/cuda/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7}

script=${1:?usage: run.sh <script.py> [args...]}
shift
exec "$PY" "$HERE/$script" "$@"
