"""Convert mirage wo_b weights to FlashInfer mxfp8_ll layout; run low-lat wo_b.

Used by B22 toward replacing gemm_fp8_tile wo_b (~68 us/tile on critical SM) with
mxfp8_ll (~9 us full op).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch

def _mxfp8():
    import sys
    sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
    from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
    return mxfp8_ll

def w8_dequant_bf16(wb: torch.Tensor, chunks: torch.Tensor) -> torch.Tensor:
    """e4m3 [N,K] + mirage w8_scale_chunks -> bf16 [N,K] (exact for e4m3*2^k)."""
    # local copy of moe demo w8_dequant, then bf16
    N, Kw = wb.shape
    n = torch.arange(N, device=wb.device)
    k32 = torch.arange(Kw // 32, device=wb.device)
    byte = 16 * (n % 32)[:, None] + 4 * ((n % 128) // 32)[:, None] + (k32 % 4)[None, :]
    sc = chunks[(n // 128)[:, None], (k32 // 4)[None, :], byte].to(torch.float32) - 127
    scale = torch.exp2(sc).repeat_interleave(32, 1)
    return (wb.view(torch.float8_e4m3fn).to(torch.float32) * scale).bfloat16()

def prepare_wo_b_ll(weight_e4m3: torch.Tensor, scales_chunks: torch.Tensor):
    """Return (w_q, w_s) for mxfp8_ll.linear from mirage fp8 weight tensors."""
    mx = _mxfp8()
    w_bf16 = w8_dequant_bf16(weight_e4m3, scales_chunks)
    return mx.quantize(w_bf16)

def wo_b_ll(act_bf16: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor,
            out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """act_bf16 [M,K] -> bf16 [M,N] via mxfp8 quant + linear."""
    mx = _mxfp8()
    a_q, a_s = mx.quantize(act_bf16.contiguous())
    return mx.linear(a_q, a_s, w_q, w_s, out=out)


def wo_b_ll_mxfp8(a_q: torch.Tensor, a_s: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor,
                  out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Pre-quantized act (fused_rope_wo_a FlashInfer layout) -> bf16 [M,N]."""
    mx = _mxfp8()
    if a_q.dtype == torch.float8_e4m3fn:
        a_q = a_q.view(torch.uint8)
    return mx.linear(a_q, a_s, w_q, w_s, out=out)
