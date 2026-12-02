"""Is the shared 6.8e-3 a per-row scale (i.e. the softmax denominator) rather than a direction?

    python row_scale.py [layer]

`o = (P @ V) / l`. An error in `l` alone would be a common factor on each head's whole 512-vector: fitting one scale
per row would absorb it and leave only what the numerator is wrong by. A direction error would not fit at all. This
does the fit on the golden and on the chain against exact math, and prints both the scale and what is left.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
RUN = sys.argv[2] if len(sys.argv) > 2 else "/opt/dlami/nvme/saboxu/runs/e2e40_rep.yFRCps"
pos = 31906
p = f"layers.{L}.attn."
G = f"{A.PRE}/layers/step1"


def resid(name):
    return np.fromfile(f"{G}/{name}.f32", np.float32).reshape(4, A.HID).astype(np.float64)


if L == 0:
    pre, rin = np.array([1.0, 0, 0, 0]), resid("L00_in")
else:
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
    rin = resid(f"{G}/L{L:02d}_eg_y.f32") if os.path.exists(f"{G}/L{L:02d}_eg_y.f32") else resid(f"{G}/L{L-1:02d}_mpost")

x = A.rms(pre @ rin, A.read(f"layers.{L}.attn_norm.weight").double().numpy())
qr = A.rms(A.deq(p + "wq_a") @ x, A.read(p + "q_norm.weight").double().numpy())
q = A.rope((A.deq(p + "wq_b") @ qr).reshape(A.HEADS, A.D), pos)
k_now = A.rms(A.deq(p + "wkv") @ x, A.read(p + "kv_norm.weight").double().numpy())
k_now = A.act_quant(A.rope(k_now, pos), 32)
rows = A.pool_row(L, pos)
assert rows[-1] is None
kv = np.stack([k_now if r is None else r for r in rows])
sink = A.read(p + "attn_sink").double().numpy()
s = (q @ kv.T) / np.sqrt(A.D)
m = s.max(1)
e = np.exp(s - m[:, None])
den = e.sum(1) + np.exp(sink - m)
exact = (e @ kv) / den[:, None]          # [64, 512], rope space, before the inverse rotation


def rd16(path):
    return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


gold = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_rope.bin") for r in range(8)]).reshape(-1, A.D)
ch = np.stack([rd16(f"{RUN}/dump/attn{L:02d}_buf_o_q{'' if r == 0 else '_r%d' % r}.bin") for r in range(8)]) \
    .reshape(-1, A.D)

n = np.linalg.norm(exact)
print("layer %d, %d heads; |exact| %.3f" % (L, A.HEADS, n))
print("  %-8s %10s %10s %10s %12s" % ("", "raw", "per-row a", "after a", "per-row a range"))
for nm, v in (("golden", gold), ("chain", ch)):
    a = (v * exact).sum(1) / (exact * exact).sum(1)
    left = v - a[:, None] * exact
    print("  %-8s %10.3e %10.6f %10.3e %12s"
          % (nm, np.linalg.norm(v - exact) / n, float(np.abs(a - 1).mean()), np.linalg.norm(left) / n,
             "%.5f..%.5f" % (a.min(), a.max())))
# and the same fit with one global scale, for contrast
for nm, v in (("golden", gold), ("chain", ch)):
    a = float((v * exact).sum() / (exact * exact).sum())
    print("  %-8s one global scale %.6f -> residual %.3e"
          % (nm, a, np.linalg.norm(v - a * exact) / n))
