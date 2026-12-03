"""The quantization wrappers the mega benches import from SGLang.

Each one forwards to flashinfer, which is what SGLang's own definition does. Kept
argument-for-argument identical to sglang/srt/layers/quantization/fp8_utils.py, so a
number measured through the stub is the number measured through the framework.
"""

from typing import Tuple

import torch
from flashinfer import SfLayout, mxfp8_quantize


def flashinfer_mxfp8_quantize(
    input: torch.Tensor,
    is_sf_swizzled_layout: bool = True,
    alignment: int = 32,
    backend: str = "cute-dsl",
) -> Tuple[torch.Tensor, torch.Tensor]:
    return mxfp8_quantize(
        input,
        is_sf_swizzled_layout=is_sf_swizzled_layout,
        alignment=alignment,
        backend=backend,
        sf_swizzle_layout=(
            SfLayout.layout_128x4 if is_sf_swizzled_layout else SfLayout.layout_linear
        ),
    )


def flashinfer_bmm_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
    backend: str = "cute-dsl",
) -> torch.Tensor:
    return torch.ops.flashinfer.bmm_fp8(A, B, As, Bs, out_dtype)
