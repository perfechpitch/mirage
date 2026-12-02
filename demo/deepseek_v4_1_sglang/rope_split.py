"""Body vs RoPE columns, and what the 0/1-ulp split implies about the fp32 values underneath.

    python rope_split.py <dump_dir> <layer>

For each rank: mean |o-g| in bf16 ulps (elements above a quarter of the row rms), split into the 448 body
columns and the 64 trailing RoPE columns; then the same pooled. Then the inversion: if the two fp32 values
that were rounded to bf16 differ by delta (in bf16 ulp units), the share of elements that land on different
bf16 values is min(delta, 1) for delta uniform, so the measured share gives the underlying delta.
"""
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
LL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
REF = Path("/tmp/dec_ref2/layers/step1/io")
DIM, RD = 512, 64


def rd(p):
    return (np.fromfile(p, np.uint16).astype(np.uint32) << 16).view(np.float32)


body_u, body_n, rope_u, rope_n, diff_n, all_n = 0.0, 0, 0.0, 0, 0, 0
print("%-5s %10s %10s %9s %9s" % ("rank", "body ulp", "rope ulp", "body 1u", "rope 1u"))
for r in range(8):
    p = D / ("attn%02d_buf_o_q%s.bin" % (LL, "" if r == 0 else "_r%d" % r))
    g = REF / ("L%02d_r%02d_o_rope.bin" % (LL, r))
    if not p.exists() or not g.exists():
        continue
    o, gg = rd(p), rd(g)
    ex = ((gg.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
    ulp = np.ldexp(1.0, (ex - 7).astype(np.int32))
    u = np.abs(o - gg) / ulp
    keep = (np.abs(gg) >= 0.25 * np.sqrt((gg.astype(np.float64) ** 2).mean())).reshape(-1, DIM)
    o, gg, u = o.reshape(-1, DIM), gg.reshape(-1, DIM), u.reshape(-1, DIM)
    kb, kr = keep.copy(), keep.copy()
    kb[:, DIM - RD:] = False
    kr[:, :DIM - RD] = False
    print("%-5d %10.3f %10.3f %8.1f%% %8.1f%%" % (
        r, u[kb].mean(), u[kr].mean(), 100 * (u[kb] >= 1).mean(), 100 * (u[kr] >= 1).mean()))
    body_u += float(u[kb].sum()); body_n += int(kb.sum())
    rope_u += float(u[kr].sum()); rope_n += int(kr.sum())
    diff_n += int((u[keep] >= 1).sum()); all_n += int(keep.sum())

print("\npooled:  body %.3f ulp (n %d)   rope %.3f ulp (n %d)   ratio %.2fx"
      % (body_u / body_n, body_n, rope_u / rope_n, rope_n, (rope_u / rope_n) / (body_u / body_n)))
print("elements differing by >= 1 ulp: %.1f%%" % (100 * diff_n / all_n))
print("(both regions are compared again, scale-free, in tail_mag.py: this file's ulp mean is biased by region size)")
