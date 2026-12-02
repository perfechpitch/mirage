"""Two ways to write the RoPE rotation of K at bf16: how often do they disagree?

    python rope_forms.py [layer] [pos]

tasks/kv_post.cuh (the KV cache writer) does
    y = bf16( fma(a, cr, -mul(b, ci)) )      # one product fused with the add
torch's rotary -- and SGLang's apply_rope_inplace -- does
    y = bf16( (a*cr) - (b*ci) )              # both products rounded, then the subtract
On the same pre-rope k (fp64 from the checkpoint, the golden's own input) this counts how many of the 64 RoPE
columns come out a bf16 ulp apart.

The fma is emulated in float128: a*c is exact there (24+24 <= 113 bits) and the sum of it with the 24-bit addend
is exact too, so one rounding to float32 is the correctly rounded fma -- numpy has no elementwise fma of its own.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = int(sys.argv[2]) if len(sys.argv) > 2 else 31906
p = f"layers.{L}.attn."
G = f"{A.PRE}/layers/step1"

if L == 0:
    rin = np.fromfile(f"{G}/L00_in.f32", np.float32).reshape(4, A.HID).astype(np.float64)
    pre = np.array([1.0, 0, 0, 0])
elif os.path.exists(f"{G}/L{L:02d}_eg_y.f32"):
    rin = np.fromfile(f"{G}/L{L:02d}_eg_y.f32", np.float32).reshape(4, A.HID).astype(np.float64)
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
else:
    rin = np.fromfile(f"{G}/L{L-1:02d}_mpost.f32", np.float32).reshape(4, A.HID).astype(np.float64)
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
x = A.rms(pre @ rin, A.read(f"layers.{L}.attn_norm.weight").double().numpy())
k = A.rms(A.deq(p + "wkv") @ x, A.read(p + "kv_norm.weight").double().numpy())

ang = pos / 10000.0 ** (torch.arange(0, A.RD, 2, dtype=torch.float64) / A.RD)
cr, ci = torch.cos(ang).float(), torch.sin(ang).float()   # fp32, as the kernel's float2 table holds them
tail = torch.from_numpy(k[-A.RD:]).float()
a, b = tail[0::2].numpy(), tail[1::2].numpy()
cn, sn = cr.numpy(), ci.numpy()


def fma(x_, y_, z_):
    """round_f32(exact(x_*y_ + z_)), i.e. __fmaf_rn, via float128."""
    return np.float32(np.longdouble(x_) * np.longdouble(y_) + np.longdouble(z_))


def mul(x_, y_):
    return np.float32(np.float32(x_) * np.float32(y_))


fused = [fma(a, cn, -mul(b, sn)), fma(b, cn, mul(a, sn))]
split = [np.float32(mul(a, cn) - mul(b, sn)), np.float32(mul(b, cn) + mul(a, sn))]

for nm, y, z in zip(("cos half (a*cr - b*ci)", "sin half (b*cr + a*ci)"), fused, split):
    A_, B_ = torch.from_numpy(y).bfloat16(), torch.from_numpy(z).bfloat16()
    d = (A_.float() - B_.float()).abs()
    ex = ((B_.float().abs().view(torch.int32) >> 23) & 0xFF).to(torch.int64) - 127
    uu = (d / torch.pow(2.0, (ex - 7).float())).numpy()
    print("%-24s differ in %5.1f%% of 32 columns   mean %.3f ulp   max %.0f ulp"
          % (nm, 100.0 * float((uu > 0).mean()), float(uu.mean()), float(uu.max())))
