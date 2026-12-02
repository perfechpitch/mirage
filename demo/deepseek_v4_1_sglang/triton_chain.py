"""Which softmax structure does SGLang's *runtime* attention actually produce?

Our `sparse_attn.cuh` reproduces `inference/kernel.py`'s tilelang `sparse_attn` bit for bit, but the golden run does not
execute that kernel: with tp_size=8 and `dsv4_attn_backend="auto"` SGLang resolves to `flashmla` (attention TP > 1,
no PD), whose decode path is `sglang/kernels/ops/attention/dsv4/decode_attention_sm100.py`:

    partial_gluon[...]   per 64-key tile: its own max, its own denominator, its own fp32 partial `p_t`
    _combine[...]        m = max(max_t, sink);  out = sum_t p_t*exp(m_t-m) / (sum_t den_t*exp(m_t-m) + exp(sink-m))
                         -> bf16 -> inverse RoPE on the *rounded* values

That is a single combine over per-tile partials, not the running online softmax (O = O*sc + ...) the tilelang kernel
uses. This script replays both on the golden's own q and K and asks which one the golden's `o_rope` came from.
"""
import argparse

import numpy as np
import torch

import attn_np as A

HID, D, RD, OL, HEADS = A.HID, A.D, A.RD, A.OL, A.HEADS
TILE = 64


def bf16(v):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(v, np.float32))).bfloat16().float()


def rr(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def online(q, kv, sink, scale, p_bf16=True):
    """The tilelang chain: a running softmax with a rescale per block (what our kernel implements)."""
    O, ssum, m = torch.zeros_like(q, dtype=torch.float32), torch.zeros(q.shape[0]), torch.full((q.shape[0],), -1e30)
    for b0 in range(0, kv.shape[0], TILE):
        blk = kv[b0:b0 + TILE]
        s = (q.float() @ blk.float().t()) * scale
        mp = m.clone()
        m = torch.maximum(mp, s.amax(1))
        sc = torch.exp(mp - m)
        P = torch.exp(s - m[:, None])
        ssum = ssum * sc + P.sum(1)
        Pb = bf16(P.numpy()) if p_bf16 else P
        O = O * sc[:, None] + Pb.float() @ blk.float()
    ssum = ssum + torch.exp(sink - m)
    return bf16((O / ssum[:, None]).numpy())


def combine(q, kv, sink, scale, p_bf16=True):
    """The Triton chain: per-tile partials, one combine, sink folded in once."""
    nt = (kv.shape[0] + TILE - 1) // TILE
    parts, dens, maxs = [], [], []
    for t in range(nt):
        blk = kv[t * TILE:(t + 1) * TILE]
        s = (q.float() @ blk.float().t()) * scale
        mx = s.amax(1)
        P = torch.exp(s - mx[:, None])
        Pb = bf16(P.numpy()) if p_bf16 else P
        parts.append(Pb.float() @ blk.float())
        dens.append(P.sum(1))
        maxs.append(mx)
    mx = torch.stack(maxs)
    m = torch.maximum(mx.amax(0), sink)
    factor = torch.exp(mx - m[None, :])
    den = (torch.stack(dens) * factor).sum(0) + torch.exp(sink - m)
    num = sum(parts[t] * factor[t][:, None] for t in range(nt))
    return bf16((num / den[:, None]).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--pos", type=int, default=31906)
    ap.add_argument("--eps", type=float, default=1e-20)
    ap.add_argument("--ref", default="/tmp/dec_ref2/layers/step1/io")
    ap.add_argument("--pre", default="/tmp/dec_ref2", help="the hook dump with the pools this step binds")
    a = ap.parse_args()
    L, pos = a.layer, a.pos
    A.PRE = a.pre
    p = f"layers.{L}.attn."
    scale = float(D ** -0.5)

    from pathlib import Path
    # the sublayer's input, reconstructed the way FINDINGS 12.19 verified it (5120/5120 bit-exact):
    # x = RMSNorm(sum_c pre_c * in_c) * gamma(attn_norm)
    _pre = np.fromfile(f"{a.pre}/layers/step1/L{L:02d}_ct_pre.f32", np.float32)
    _in = np.fromfile(f"{a.pre}/layers/step1/L{L:02d}_in.f32", np.float32).reshape(4, HID)
    x = A.rmsnorm(torch.from_numpy(_pre) @ torch.from_numpy(_in), A.read(f"layers.{L}.attn_norm.weight"), 1e-20).float()
    qn, kvn = A.read(p + "q_norm.weight"), A.read(p + "kv_norm.weight")
    sink = A.read(p + "attn_sink").float()
    lst = A.window_kv(pos, L)
    kn = A.act_quant_deq(A.rope_apply(A.rmsnorm(A.deq(p + "wkv") @ x, kvn, a.eps), pos))
    kv = torch.stack([kn if b is None else A.deq_row(b) for _p, b in lst])
    qr = A.rmsnorm(A.deq(p + "wq_a") @ x, qn, a.eps)

    print(f"L{L}: the two softmax structures against the golden's own o_rope ({a.ref})")
    print(f"{'rank':>5} {'online':>10} {'combine':>10} {'combine, P fp32':>16} {'|o|':>9}")
    tot = np.zeros(4)
    for r in range(8):
        q0 = r * (HEADS // 8) * D
        q = A.rope_apply((A.deq(p + "wq_b", rows=slice(q0, q0 + (HEADS // 8) * D)) @ qr.float())
                         .view(HEADS // 8, D), pos)
        g = torch.frombuffer(bytearray(Path(f"{a.ref}/L{L:02d}_r{r:02d}_o_rope.bin").read_bytes()),
                             dtype=torch.uint16).view(torch.bfloat16).float().reshape(-1)
        o1 = online(q, kv, sink[r * 8:r * 8 + 8], scale).reshape(-1).numpy()
        o2 = combine(q, kv, sink[r * 8:r * 8 + 8], scale).reshape(-1).numpy()
        o3 = combine(q, kv, sink[r * 8:r * 8 + 8], scale, p_bf16=False).reshape(-1).numpy()
        gv = g.numpy()
        d1, d2, d3 = rr(o1, gv), rr(o2, gv), rr(o3, gv)
        tot += [d1, d2, d3, np.linalg.norm(gv)]
        print(f"{r:>5} {d1:>10.5f} {d2:>10.5f} {d3:>16.5f} {np.linalg.norm(gv):>9.4f}")
    print(f"mean: online {tot[0] / 8:.5f}   combine {tot[1] / 8:.5f}   combine/P-fp32 {tot[2] / 8:.5f}")


if __name__ == "__main__":
    main()
