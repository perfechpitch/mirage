"""Is the 2x RoPE-column excess in `o` just the tail columns being smaller?

    python tail_mag.py <dump_dir> <layer>

`o`'s error is an accumulation error: it scales with the row's norm (every term of the sum), not with each
element's own magnitude. A bf16 ulp is sized by the element, so a region whose entries are smaller shows more
ulps for the same error. This prints, per region (the 448 body columns and the 64 RoPE ones), the region's rms
magnitude, its error in ulps, its error as a fraction of the row rms, and its error relative to its own rms --
the last being the one that lets two regions be compared at all.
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


ulp_e, ulp_n = {"b": 0.0, "r": 0.0}, {"b": 0, "r": 0}     # sum of errors in ulp, count
mag2 = {"b": 0.0, "r": 0.0}                              # sum of squares of the golden's entries
rr2 = {"b": 0.0, "r": 0.0}                               # error squared, in units of the row rms
rr_n, rr2_row = 0, 0.0                                   # for the row rms itself
over = {"b": 0, "r": 0}

for r in range(8):
    p = D / ("attn%02d_buf_o_q%s.bin" % (LL, "" if r == 0 else "_r%d" % r))
    g = REF / ("L%02d_r%02d_o_rope.bin" % (LL, r))
    if not p.exists() or not g.exists():
        continue
    o = rd(p).astype(np.float64).reshape(-1, DIM)
    gg = rd(g).astype(np.float64).reshape(-1, DIM)
    ex = ((gg.astype(np.float32).view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
    u = np.abs(o - gg) / np.ldexp(1.0, (ex - 7).astype(np.int32))
    n = np.sqrt((gg ** 2).mean(1))                        # the row's own norm: the yardstick
    rr_n += n.size
    rr2_row += float((n ** 2).sum())
    for sl, k in ((slice(0, DIM - RD), "b"), (slice(DIM - RD, DIM), "r")):
        ulp_e[k] += float(u[:, sl].sum()); ulp_n[k] += u[:, sl].size
        mag2[k] += float((gg[:, sl] ** 2).sum())
        rr2[k] += float((((o[:, sl] - gg[:, sl]) / n[:, None]) ** 2).sum())
        over[k] += int((u[:, sl] >= 1).sum())

row = np.sqrt(rr2_row / rr_n)
print("%-10s %8s %10s %14s %14s %8s" % ("region", "|o| rms", "err ulp", "err / |o| rms", "err / row rms", ">=1 ulp"))
for k, nm in (("b", "body 448"), ("r", "tail  64")):
    m = np.sqrt(mag2[k] / ulp_n[k])
    print("%-10s %8.4f %10.3f %14.3e %14.3e %7.1f%%"
          % (nm, m, ulp_e[k] / ulp_n[k], np.sqrt(rr2[k] / ulp_n[k]) * row / m,
             np.sqrt(rr2[k] / ulp_n[k]), 100.0 * over[k] / ulp_n[k]))

rel = lambda k: np.sqrt(rr2[k] / ulp_n[k]) * row / np.sqrt(mag2[k] / ulp_n[k])   # noqa: E731
print("\nrow rms %.4f;  tail/body: %.2fx in ulps, %.2fx relative to each region's own rms"
      % (row, (ulp_e["r"] / ulp_n["r"]) / (ulp_e["b"] / ulp_n["b"]), rel("r") / rel("b")))
