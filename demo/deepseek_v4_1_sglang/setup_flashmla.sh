#!/usr/bin/env bash
# Fetch the FlashMLA source tree that the fused attention launch compiles.
#
# The megakernel includes csrc/cuda_kernels/.../head64/kernel.cuh directly and
# third_party/FlashMLA is not tracked in this repository. This script pins the
# upstream commit, pulls its cutlass submodule, and applies the local patch that
# adds the caller-owned output, the H=8 native 584-byte KV reads, the compact
# 256-thread CTA and the single raw staging tile.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DEST="$ROOT/third_party/FlashMLA"
PATCH_FILE="$ROOT/demo/deepseek_v4_1_sglang/flashmla_v41_native_kv.patch"
COMMIT=98cea9223f942d0dac14e19a7151da860207d169

if [[ ! -d "$DEST/.git" ]]; then
  mkdir -p "$ROOT/third_party"
  git clone https://github.com/deepseek-ai/FlashMLA "$DEST"
fi

git -C "$DEST" fetch --all --tags
git -C "$DEST" checkout "$COMMIT"
git -C "$DEST" submodule update --init --recursive

if git -C "$DEST" apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
  echo "the patch is already applied"
else
  git -C "$DEST" apply "$PATCH_FILE"
  echo "applied $PATCH_FILE"
fi

test -f "$DEST/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh" ||
  { echo "kernel.cuh is missing after setup" >&2; exit 1; }
echo "FlashMLA ready at $COMMIT"
