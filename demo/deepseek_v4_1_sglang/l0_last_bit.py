"""Where does L0's last bit go: the mHC coefficients, or the GEMM under them?

    python l0_last_bit.py [run] [layer]

At L0 83.8% of the residual stream is bit-identical to the reference and the rest is 1-2 bf16 ulps (residual_ulp.py).
Two candidates remain, and they need different responses: the mixing coefficients (a handful of numbers, easy to be
wrong in the last bit, and wrong in the same direction for every element of the row) or the wo_a/wo_b arithmetic under
them (an accumulation order, hard to match). This compares the coefficients first -- ours against the reference's own
recorded ones -- and then re-derives the row from the reference's coefficients and the kernel's own GEMM output, so the
two contributions can be separated.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_knew2.HyDrza") / "dump"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 0
G = Path("/tmp/dec_ref2/layers/step1")


def rel(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


def g32(n):
    return np.fromfile(G / n, np.float32)


pairs = [("comb", "attn%02d_buf_hc_coef.bin" % L, "L%02d_ct_comb.f32" % L),
         ("post", "attn%02d_buf_hc_coef.bin" % L, "L%02d_ct_post.f32" % L)]
for what, ours_p, gold_p in pairs:
    ours = rd_bf16(RUN / ours_p)
    gold = g32(gold_p) if (G / gold_p).exists() else None
    print("%-5s ours %d elems, reference %s" % (what, ours.size, "missing" if gold is None else "%d" % gold.size))

# how do they line up? print the shapes and a few values of each
for what, ours_p, gold_p in pairs:
    ours, gold = rd_bf16(RUN / ours_p), g32(gold_p) if (G / gold_p).exists() else None
    print("\n== %s\n   ours[:12] %s" % (what, np.round(ours[:12], 6).tolist()))
    if gold is not None:
        print("   ref [:12] %s" % np.round(gold[:12], 6).tolist())
        if gold.size == ours.size:
            print("   relRMS %.3e   identical %.1f%%" % (rel(ours, gold), 100 * np.mean(ours == gold)))
