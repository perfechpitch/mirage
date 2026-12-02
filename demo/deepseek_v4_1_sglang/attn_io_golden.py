"""Per-rank attention IO against the golden, for one --dump directory (after the _r{rank} suffix fix).

    python attn_io_golden.py <dump_dir> <layer> [node]

node: o_q (RoPE-space o, bf16) | o_inv | oa | y_part. Default o_q.
"""
import sys
from pathlib import Path

import numpy as np
import torch as T

D = Path(sys.argv[1])
LL = int(sys.argv[2])
NODE = sys.argv[3] if len(sys.argv) > 3 else "o_q"
IO = Path("/tmp/dec_ref2/layers/step1/io")
GOLD = {"o_q": "o_rope", "o_inv": "o_inv", "oa": "oa", "y_part": "y_part"}[NODE]

print("%-6s %-10s %10s %10s %8s" % ("rank", NODE, "vs golden", "golden |x|", "ulp>1.5"))
tot, n = 0.0, 0
for r in range(8):
    p = D / ("attn%02d_buf_%s%s.bin" % (LL, NODE, "" if r == 0 else "_r%d" % r))
    g = IO / ("L%02d_r%02d_%s.bin" % (LL, r, GOLD))
    if not p.exists() or not g.exists():
        print("%-6d missing %s" % (r, p.name if not p.exists() else g.name))
        continue
    gb = np.fromfile(g, np.uint8)
    if NODE in ("o_q", "o_inv"):
        cb = np.fromfile(p, np.uint16)
        c = (cb.astype(np.uint32) << 16).view(np.float32)
        gg = (np.frombuffer(gb.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        c = np.frombuffer(p.read_bytes(), np.uint8)
        gg = gb
        if NODE == "oa":
            c = T.frombuffer(bytearray(c.tobytes()), dtype=T.float8_e4m3fn).float().numpy()
            gg = T.frombuffer(bytearray(gb.tobytes()), dtype=T.float8_e4m3fn).float().numpy()
        else:
            c = np.frombuffer(p.read_bytes(), np.float32)
            gg = np.frombuffer(gb.tobytes(), np.float32)
    if c.size != gg.size:
        print("%-6d size %d vs %d" % (r, c.size, gg.size))
        continue
    rel = float(np.linalg.norm(c.astype(np.float64) - gg) / np.linalg.norm(gg))
    if NODE in ("o_q", "o_inv"):
        ex = ((gg.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
        ulp = np.ldexp(1.0, (ex - 8).astype(np.int32))
        keep = np.abs(gg) >= 0.25 * np.sqrt((gg.astype(np.float64) ** 2).mean())
        frac = 100 * float((np.abs(c - gg) / ulp)[keep].mean() > 1.5)
        frac = 100 * float(((np.abs(c - gg) / ulp)[keep] > 1.5).mean())
        print("%-6d %-10s %10.3e %10.3f %7.1f%%" % (r, NODE, rel, np.linalg.norm(gg) / np.sqrt(gg.size), frac))
    else:
        print("%-6d %-10s %10.3e %10.3f" % (r, NODE, rel, np.linalg.norm(gg) / np.sqrt(gg.size)))
    tot += rel
    n += 1
if n:
    print("mean %.3e over %d ranks" % (tot / n, n))
