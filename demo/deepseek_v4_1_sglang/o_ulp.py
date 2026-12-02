"""ULP histogram of the attention's o against the golden, over all 8 ranks of one dump (per-rank files).

    python o_ulp.py <dump_dir> <layer ...>
"""
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
IO = Path("/tmp/dec_ref2/layers/step1/io")
BINS = [0, 0.5, 1.5, 2.5, np.inf]
NAMES = ("<0.5", "0.5-1.5", "1.5-2.5", ">2.5")

for LL in (int(a) for a in sys.argv[2:]):
    hist = np.zeros(4)
    tot = 0
    for r in range(8):
        p = D / ("attn%02d_buf_o_q%s.bin" % (LL, "" if r == 0 else "_r%d" % r))
        g = IO / ("L%02d_r%02d_o_rope.bin" % (LL, r))
        if not p.exists() or not g.exists():
            continue
        o = (np.fromfile(p, np.uint16).astype(np.uint32) << 16).view(np.float32)
        gg = (np.fromfile(g, np.uint16).astype(np.uint32) << 16).view(np.float32)
        ex = ((gg.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
        ulp = np.ldexp(1.0, (ex - 7).astype(np.int32))
        keep = np.abs(gg) >= 0.25 * np.sqrt((gg.astype(np.float64) ** 2).mean())
        u = (np.abs(o - gg) / ulp)[keep]
        hist += np.histogram(u, bins=BINS)[0]
        tot += int(keep.sum())
    print("L%02d  (%d values)" % (LL, tot), "  ".join("%s %.1f%%" % (n, 100 * h / tot) for n, h in zip(NAMES, hist)))
