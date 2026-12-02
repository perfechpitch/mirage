"""The body columns of the new row are on a 64-column scale grid; the reference's rows are on a 32-column one.

    python body_grid.py [layer]

`mega_kv_store` gives each 64-column group one e8m0 exponent (8 threads reduce, `d < 64 / N`); the reference's 528-byte
row carries 16 scale bytes, one per 32 columns, so it can pick a smaller exponent for one half of a 64-group and keep
a bit that we lose. Both quantizers here are `attn64.act_quant`, which is the verified one; the 32-column form is the
reference's and the 64-column form is what the native store does.
"""
import sys

import numpy as np

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = 31906
p = f"layers.{L}.attn."
G = f"{A.PRE}/layers/step1"
if L == 0:
    pre, rin = np.array([1.0, 0, 0, 0]), np.fromfile(f"{G}/L00_in.f32", np.float32).reshape(4, A.HID).astype(np.float64)
else:
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
    rin = np.fromfile(f"{G}/L{L:02d}_in.f32", np.float32).reshape(4, A.HID).astype(np.float64)
x = A.rms(pre @ rin, A.read(f"layers.{L}.attn_norm.weight").double().numpy())
k = A.rms(A.deq(p + "wkv") @ x, A.read(p + "kv_norm.weight").double().numpy())

for nm, v in (("pre-rope k", k), ("rotated k", A.rope(k, pos))):
    q32 = A.act_quant(v, 32)
    q64 = np.concatenate([A.act_quant(v[s:s + 64], 64) for s in range(0, v.size, 64)])
    d = q32 != q64
    print("%-11s %d columns: the 64-column scale differs from the reference's 32-column one on %5.2f%% of columns;"
          " |dq|/|q| %.3e, against the quantization's own %.3e"
          % (nm, v.size, 100.0 * d.mean(), np.linalg.norm(q32 - q64) / np.linalg.norm(q32),
             np.linalg.norm(v - q32) / np.linalg.norm(v)))
