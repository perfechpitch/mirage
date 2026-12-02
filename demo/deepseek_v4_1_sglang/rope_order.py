"""Does the order of "bf16 store" and "rope" on K change the cache bits?

    python rope_order.py [layer] [pos]

Ours (tasks/kv_post.cuh, MEGA path): y_f32 = rms(part) -> rope(y_f32) -> bf16 store.
The alternative the golden could use:  y_bf16 = bf16(rms(part)) -> rope(y_bf16) -> bf16 store.
Both are bf16 caches of the same k; this counts how often the two disagree, on the 64 RoPE columns only (the
body is untouched by rope, so the two orders are identical there by construction).
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = int(sys.argv[2]) if len(sys.argv) > 2 else 31906
p = f"layers.{L}.attn."

if L == 0:
    rin = np.fromfile(f"{A.PRE}/layers/step1/L00_in.f32", np.float32).reshape(4, A.HID).astype(np.float64)
    pre = np.array([1.0, 0, 0, 0])
else:
    rin = np.fromfile(f"{A.PRE}/layers/step1/L{L-1:02d}_mpost.f32", np.float32).reshape(4, A.HID).astype(np.float64)
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
x = A.rms(pre @ rin, A.read(f"layers.{L}.attn_norm.weight").double().numpy())
k = A.rms(A.deq(p + "wkv") @ x, A.read(p + "kv_norm.weight").double().numpy())


def rot(v, cast=None):
    """RoPE on the last RD, optionally rounding the un-rotated vector to bf16 first."""
    v = torch.from_numpy(np.asarray(v)).float().clone()
    if cast is not None:
        v = cast(v)
    ang = pos / 10000.0 ** (torch.arange(0, A.RD, 2, dtype=torch.float64) / A.RD)
    c, s = torch.cos(ang).float(), torch.sin(ang).float()
    t = v[-A.RD:].reshape(-1, 2)
    re, im = t[:, 0].clone(), t[:, 1].clone()
    t[:, 0] = re * c - im * s
    t[:, 1] = re * s + im * c
    return t.reshape(-1)


rown = rot(k).bfloat16()
rq = rot(k, cast=lambda t: t.bfloat16().float()).bfloat16()

d = (rown.float() - rq.float()).abs()
ex = ((rq.float().abs().view(torch.int32) >> 23) & 0xFF).to(torch.int64) - 127
ulp = torch.pow(2.0, (ex - 7).float())
u = (d / ulp).numpy()
print("rope-then-cast vs cast-then-rope: differ in %.1f%% of the 64 RoPE columns, mean %.3f ulp, max %.0f"
      % (100.0 * float((u > 0).mean()), float(u.mean()), float(u.max())))
