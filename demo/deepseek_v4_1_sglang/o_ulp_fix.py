"""The ulp histogram of o against the golden, with the bf16 ulp defined correctly.

    python o_ulp_fix.py <dump_dir> <layer ...>

bfloat16 has an 8-bit exponent and 7 explicit mantissa bits, so the spacing at magnitude 2^e is 2^(e-7):
nextafter(1.0) is 1.0078125. The previous scripts used 2^(e-8), i.e. half an ulp, which is why the 0.5-1.5
bucket came out empty and every difference read as twice its size.
"""
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
IO = Path("/tmp/dec_ref2/layers/step1/io")
BINS = [0, 0.5, 1.5, 2.5, 3.5, np.inf]
NAMES = ("0", "1", "2", "3", ">=4")
WIDE = [0, 0.5, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5, np.inf]


def rd(p, dt=np.uint16):
    b = np.fromfile(p, dt)
    if dt == np.uint16:
        return (b.astype(np.uint32) << 16).view(np.float32)
    return b


for LL in (int(a) for a in sys.argv[2:]):
    hist = np.zeros(len(BINS) - 1)
    wide = np.zeros(len(WIDE) - 1)
    tot = 0
    for r in range(8):
        p = D / ("attn%02d_buf_o_q%s.bin" % (LL, "" if r == 0 else "_r%d" % r))
        g = IO / ("L%02d_r%02d_o_rope.bin" % (LL, r))
        if not p.exists() or not g.exists():
            continue
        o, gg = rd(p), rd(g)
        ex = ((gg.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
        ulp = np.ldexp(1.0, (ex - 7).astype(np.int32))     # bf16: 7 explicit mantissa bits
        keep = np.abs(gg) >= 0.25 * np.sqrt((gg.astype(np.float64) ** 2).mean())
        u = (np.abs(o - gg) / ulp)[keep]
        hist += np.histogram(u, bins=BINS)[0]
        wide += np.histogram(u, bins=WIDE)[0]
        tot += int(keep.sum())
    print("L%02d (%d values)  " % (LL, tot) + "  ".join("%s ulp %.1f%%" % (n, 100 * h / tot)
                                                        for n, h in zip(NAMES, hist)))
    print("      wide: " + "  ".join("%s %.2f%%" % (n, 100 * h / tot)
                                     for n, h in zip(("1", "2", "3-4", "5-8", "9-16", "17-32", ">32"), wide)))
