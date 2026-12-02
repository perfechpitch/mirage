"""The chain against two independent reference launches, which is the only criterion the numbers support.

    python band_ratio.py <chain_dump> [A] [B]

`ref_self.py` puts the reference 0.04944 from itself on the logits, so a single distance to one dump cannot say whether
a candidate is close: a candidate at 0.03 and one at 0.065 are both inside what the reference does to itself. This
prints the candidate against both launches, the two launches against each other, and the per-layer ratio
candidate/A-B -- 1.0 at the band's edge, below 1.0 meaning the candidate sits closer to a reference than two references
sit to each other.

Layers where A and B agree bit for bit are marked: there the band has zero width, so any gap is deterministic error and
the ratio is undefined rather than 1.
"""
import sys
from pathlib import Path

import numpy as np

A = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/dec_rep_a") / "layers/step1"
B = Path(sys.argv[3] if len(sys.argv) > 3 else "/tmp/dec_rep_b") / "layers/step1"
chain = Path(sys.argv[1]) / "dump" if len(sys.argv) > 1 else None


def relrms(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def f32(p):
    return np.fromfile(p, np.float32) if p.exists() else None


def bf(p):
    if not p.exists():
        return None
    u = np.frombuffer(p.read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


la, lb = f32(A / "logits.f32"), f32(B / "logits.f32")
print("== logits")
print("  A vs B                %.5f" % relrms(la, lb))
if chain:
    c = f32(chain / "logits.bin")
    if c is not None:
        print("  chain vs A            %.5f   (ratio to A-vs-B %.2f)" % (relrms(c, la), relrms(c, la) / relrms(la, lb)))
        print("  chain vs B            %.5f   (ratio to A-vs-B %.2f)" % (relrms(c, lb), relrms(c, lb) / relrms(la, lb)))
        print("  chain's mean of the two %.5f" % (0.5 * (relrms(c, la) + relrms(c, lb))))

print("\n== per layer (chain's streams_out vs the reference's st row)")
print("  %3s %11s %11s %9s" % ("L", "A vs B", "chain vs A", "ratio"))
for L in range(40):
    a, b = f32(A / ("L%02d_st.f32" % L)), f32(B / ("L%02d_st.f32" % L))
    if a is None or b is None:
        continue
    ab = relrms(a, b)
    c = bf(chain / ("attn%02d_streams_out.bin" % L)) if chain else None
    if ab == 0.0:
        print("  %3d %11s %11s %9s   (A and B identical: any gap here is deterministic)"
              % (L, "0", "-" if c is None else "%.3e" % relrms(c, a), "-"))
    else:
        print("  %3d %11.3e %11s %9s"
              % (L, ab, "-" if c is None else "%.3e" % relrms(c, a),
                 "-" if c is None else "%.2f" % (relrms(c, a) / ab)))
