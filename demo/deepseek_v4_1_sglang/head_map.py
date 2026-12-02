"""Which (head, column block) hold the elements that differ from the golden, with the correct bf16 ulp.

    python head_map.py <dump_dir> [layer]

Reads the per-rank dump files (`attn{LL}_buf_o_q_r{r}.bin`, rank 0 unsuffixed) of a run short enough that the
slot is not reused by a later layer, and reports the share off by >= 1 ulp per head and per 32-column block.
"""
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
LL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
REF = Path("/tmp/dec_ref2/layers/step1/io")
DIM, HEADS = 512, 8


def rd(p):
    return (np.fromfile(p, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(HEADS, DIM)


bad = np.zeros((HEADS, DIM // 32))
cnt = np.zeros((HEADS, DIM // 32))
tot_u = np.zeros(HEADS)
tot_n = np.zeros(HEADS)
for r in range(8):
    p = D / ("attn%02d_buf_o_q%s.bin" % (LL, "" if r == 0 else "_r%d" % r))
    g = REF / ("L%02d_r%02d_o_rope.bin" % (LL, r))
    if not p.exists() or not g.exists():
        continue
    o, gg = rd(p), rd(g)
    ex = ((np.abs(gg).view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
    ulp = np.ldexp(1.0, (ex - 7).astype(np.int32))      # bf16: 7 explicit mantissa bits
    u = np.abs(o - gg) / ulp
    big = np.abs(gg) >= 0.25 * np.sqrt((gg.astype(np.float64) ** 2).mean())
    for h in range(HEADS):
        tot_u[h] += float(u[h][big[h]].sum())
        tot_n[h] += float(big[h].sum())
        for c in range(DIM // 32):
            sl = slice(c * 32, (c + 1) * 32)
            k = big[h, sl]
            bad[h, c] += float((u[h, sl][k] >= 1).sum())
            cnt[h, c] += float(k.sum())

print("L%02d: share off by >= 1 ulp, per head row and 32-column block (percent)" % LL)
print("      " + " ".join("%4d" % (c * 32) for c in range(DIM // 32)))
for h in range(HEADS):
    print("h%d   " % h + " ".join("%4.0f" % (100.0 * bad[h, c] / max(cnt[h, c], 1)) for c in range(DIM // 32)))
print("\nby column block: " + " ".join("%d:%2.0f%%" % (c * 32, 100.0 * bad[:, c].sum() / max(cnt[:, c].sum(), 1))
                                       for c in range(DIM // 32)))
print("by head:         " + " ".join("h%d:%.0f%%" % (h, 100.0 * bad[h].sum() / max(cnt[h].sum(), 1))
                                     for h in range(HEADS)))
print("mean ulps/head:  " + " ".join("h%d:%.2f" % (h, tot_u[h] / max(tot_n[h], 1)) for h in range(HEADS)))
