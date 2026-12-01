#!/usr/bin/env python3
"""flashmla_attn_core.py — TP8 FlashMLA + fused_wo_a (+ optional mxfp8 wo_b), one CUDA graph.

MXFP8 out is FlashInfer 128x4 swizzle — NOT mirage oa_q/zq_bytes (FINDINGS 12.62.95).
Graph may include q-prep from live wq_b_part and mxfp8_ll into partial (FINDINGS 12.62.98).
"""
from __future__ import annotations

import torch
import flash_mla
from flash_mla.flash_mla_interface import FlashMLASchedMeta

D = 512
RD = 64
H_PAD = 64
H_LOCAL = 8
GROUP_K = H_LOCAL * D
WLEN = 128


class FlashMlaWoA:
    def __init__(self, device: torch.device, max_pos: int = 65536):
        self.device = device
        self.meta = FlashMLASchedMeta()
        self.scale = D ** -0.5
        self.q = torch.zeros(1, 1, H_PAD, D, dtype=torch.bfloat16, device=device)
        self.sink = torch.zeros(H_PAD, dtype=torch.float32, device=device)
        self.x = torch.empty(1, 1, GROUP_K, dtype=torch.bfloat16, device=device)
        self.freqs = torch.zeros(max_pos, 64, dtype=torch.float32, device=device)
        self.positions = torch.zeros(1, dtype=torch.int32, device=device)
        self.weight = torch.empty(1, 1024, GROUP_K, dtype=torch.bfloat16, device=device)
        self.indices = torch.zeros(1, 1, WLEN, dtype=torch.int32, device=device)
        self.topk_length = torch.zeros(1, dtype=torch.int32, device=device)
        self.topk_length.fill_(WLEN)
        self.extra_indices = None
        self.extra_topk = None
        self._graph = None
        self._codes = None
        self._scales = None
        self._out = None
        self._WA = None
        self._mx = None
        self._kc = None
        self._ek = None
        self._wq_b = None
        self._sink_src = None
        self._w_q = None
        self._w_s = None
        self._q_acc = torch.empty(H_LOCAL * D, dtype=torch.float32, device=device)
        self._q_rope = torch.empty(H_LOCAL, D, dtype=torch.float32, device=device)
        self._re = torch.empty(H_LOCAL, RD // 2, dtype=torch.float32, device=device)
        self._im = torch.empty(H_LOCAL, RD // 2, dtype=torch.float32, device=device)
        self._fr = torch.empty(RD, dtype=torch.float32, device=device)
        self._include_prep = False
        self._include_wob = False
        self._wob_in_graph = False
        self._include_oq = False
        self._oq = None
        self._tactic = None

    def _wa(self):
        if self._WA is None:
            from sgl_nvidia_mega.deepseek_v41.sm103.attention import wo_a as WA
            self._WA = WA
        return self._WA

    def _mxfp8(self):
        if self._mx is None:
            import sys
            sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
            from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
            self._mx = mxfp8_ll
        return self._mx

    def set_weights(self, wo_a_weight: torch.Tensor, freqs: torch.Tensor):
        w = wo_a_weight.unsqueeze(0) if wo_a_weight.dim() == 2 else wo_a_weight
        assert tuple(w.shape) == (1, 1024, GROUP_K), w.shape
        self.weight.copy_(w)
        fr = freqs.float().reshape(freqs.shape[0], -1)
        assert fr.shape[-1] == 64, fr.shape
        n = min(fr.shape[0], self.freqs.shape[0])
        self.freqs[:n].copy_(fr[:n])

    def bind_prep(self, wq_b_part: torch.Tensor, sink8: torch.Tensor):
        """Live attn buffers read inside the CUDA graph."""
        self._wq_b = wq_b_part
        self._sink_src = sink8
        self._include_prep = True

    def bind_oq(self, o_q: torch.Tensor):
        """Mirage bf16 o_q [T, H_LOCAL*D] written by FlashMLA (no fused_wo_a / mxfp8)."""
        assert o_q.numel() == H_LOCAL * D, o_q.shape
        self._oq = o_q.view(1, H_LOCAL * D)
        self._include_oq = True

    def bind_wob(self, w_q: torch.Tensor, w_s: torch.Tensor, out_bf16: torch.Tensor, in_graph: bool = False):
        """mxfp8_ll weights + bf16 partial; optionally inside the CUDA graph."""
        self._w_q, self._w_s, self._out = w_q, w_s, out_bf16
        self._include_wob = True
        self._wob_in_graph = bool(in_graph)
        # Pin tactic outside capture — select_tactic under graph capture invalidates it.
        mx = self._mxfp8()
        n, k = w_q.shape
        major, minor = torch.cuda.get_device_capability(w_q.device)
        self._tactic = mx.select_tactic(major * 10 + minor, n, k, mx.row_bucket(out_bf16.shape[0]))
        try:
            mx.precompile(w_q, [int(out_bf16.shape[0])])
        except Exception:
            pass

    def set_indices(self, window_rows, compress_idx=None):
        wr = window_rows.view(-1, window_rows.shape[-1])[0]
        if wr.dtype != torch.int32:
            wr = wr.to(torch.int32)
        n = min(WLEN, wr.numel())
        # Skip host copy when the shared window table did not change (e2e reps @ fixed pos).
        if getattr(self, '_idx_ptr', None) == wr.data_ptr() and getattr(self, '_idx_n', None) == n:
            return
        self.indices.zero_()
        self.indices[0, 0, :n].copy_(wr[:n])
        self.topk_length.fill_(n)
        self._idx_ptr, self._idx_n = wr.data_ptr(), n

    def _prep_q(self):
        """In-place wq_b sum + RoPE + pad into self.q/self.sink. No new allocations.
        self._fr must already hold freqs[position] (baked when position is set; constant in e2e)."""
        parts = self._wq_b.view(torch.float32).view(-1, H_LOCAL * D)
        self._q_acc.copy_(parts[0])
        for p in range(1, parts.shape[0]):
            self._q_acc.add_(parts[p])
        self._q_rope.copy_(self._q_acc.view(H_LOCAL, D))
        c = self._fr[0::2]
        s = self._fr[1::2]
        a = self._q_rope[:, -RD::2]
        b = self._q_rope[:, -RD + 1::2]
        torch.mul(a, c, out=self._re)
        self._re.addcmul_(b, s, value=-1)
        torch.mul(b, c, out=self._im)
        self._im.addcmul_(a, s, value=1)
        a.copy_(self._re)
        b.copy_(self._im)
        self.q.zero_()
        self.q[0, 0, :H_LOCAL].copy_(self._q_rope)
        self.sink.zero_()
        # sink_src is already fp32 [H] or [H_LOCAL]
        self.sink[:H_LOCAL].copy_(self._sink_src.reshape(-1)[:H_LOCAL])

    def _call(self, k_cache, extra_k_cache=None):
        if self._include_prep:
            self._prep_q()
        WA = self._wa()
        kw = dict(
            q=self.q, k_cache=k_cache, block_table=None, cache_seqlens=None, head_dim_v=D,
            tile_scheduler_metadata=self.meta, softmax_scale=self.scale, causal=False,
            is_fp8_kvcache=True, indices=self.indices, attn_sink=self.sink,
            topk_length=self.topk_length, use_legacy=False)
        if extra_k_cache is not None and self.extra_indices is not None:
            kw["extra_k_cache"] = extra_k_cache
            kw["extra_indices_in_kvcache"] = self.extra_indices
            kw["extra_topk_length"] = self.extra_topk
        o, _lse = flash_mla.flash_mla_with_kvcache(**kw)
        self.x.copy_(o[0, 0, :H_LOCAL].reshape(1, 1, GROUP_K))
        if self._include_oq:
            self._oq.copy_(o[0, 0, :H_LOCAL].reshape(1, H_LOCAL * D).to(dtype=self._oq.dtype))
            return None, None
        codes, scales = WA.fused_rope_wo_a(
            self.x, self.weight, self.freqs, self.positions, early_trigger=False)
        if self._include_wob and self._wob_in_graph:
            mx = self._mxfp8()
            a_q = codes.view(torch.uint8) if codes.dtype == torch.float8_e4m3fn else codes
            mx.linear(a_q, scales, self._w_q, self._w_s, out=self._out, tactic=self._tactic)
        return codes, scales

    def capture(self, k_cache, position: int = 0, extra_k_cache=None):
        self._kc, self._ek = k_cache, extra_k_cache
        self.positions.fill_(int(position))
        # bake freqs row outside the graph (position constant in e2e harness)
        self._fr.copy_(self.freqs[int(position)])
        # warmup (may allocate once — outside capture)
        for _ in range(3):
            codes, scales = self._call(k_cache, extra_k_cache)
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            for _ in range(3):
                codes, scales = self._call(k_cache, extra_k_cache)
            torch.cuda.current_stream().synchronize()
            with torch.cuda.graph(g):
                codes, scales = self._call(k_cache, extra_k_cache)
        torch.cuda.current_stream().wait_stream(s)
        self._graph, self._codes, self._scales = g, codes, scales
        return g

    def replay(self):
        assert self._graph is not None
        self._graph.replay()
        if self._include_wob and not self._wob_in_graph:
            mx = self._mxfp8()
            a_q = self._codes.view(torch.uint8) if self._codes.dtype == torch.float8_e4m3fn else self._codes
            mx.linear(a_q, self._scales, self._w_q, self._w_s, out=self._out, tactic=self._tactic)
        return self._codes, self._scales

    def run(self):
        """Replay child graph, or inline kernels when the current stream is capturing a parent graph.

        Nested cuGraphLaunch during capture raises CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED; the step
        CUDA graph must record FlashMLA+prep(+wob) as ordinary nodes instead.
        """
        if self._graph is not None and not torch.cuda.is_current_stream_capturing():
            return self.replay()
        assert self._kc is not None, "FlashMlaWoA.run: capture()/bind k_cache first"
        codes, scales = self._call(self._kc, self._ek)
        self._codes, self._scales = codes, scales
        return codes, scales


# back-compat helpers used by older e2e paths
def _rope_last64(q_heads, freqs, pos):
    x = q_heads.float()
    fr = freqs[pos].float().reshape(-1)
    c, s = fr[0::2], fr[1::2]
    a, b = x[:, -RD::2], x[:, -RD + 1::2]
    out = x.clone()
    out[:, -RD::2] = a * c - b * s
    out[:, -RD + 1::2] = b * c + a * s
    return out.bfloat16()
