"""The acceptance band: how far SGLang lands from itself between two launches, layer by layer, next to how
far the chain lands from one of them.

    python band_layers.py <chain_dump> [golden_a] [golden_b]

golden_a = /tmp/dec_ref, golden_b = /tmp/dec_ref2: two launches of the same SGLang config on the same
prompt and position (only b has logits). The chain's layer output is `*_streams_out` (mHC's four streams,
dumped in its own bf16); the reference's is `L{ll}_st.f32`. `attn{ll}_x_out` is rank 0's partial sum, not
the row, so it is not comparable.
"""
import sys
from pathlib import Path

import numpy as np

A = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/dec_ref") / "layers" / "step1"
B = Path(sys.argv[3] if len(sys.argv) > 3 else "/tmp/dec_ref2") / "layers" / "step1"
D = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def rel(x, y):
    if x is None or y is None or x.size != y.size:
        return None
    return float(np.linalg.norm(x.astype(np.float64) - y) / np.linalg.norm(y))


def rdf(p):
    return np.fromfile(p, np.float32) if p.exists() else None


def rd_any(p):
    """A chain buffer, bf16 or fp32, widened to fp32 (bf16 -> fp32 is exact)."""
    if not p.exists():
        return None
    u = np.frombuffer(p.read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


print("%3s %11s %11s" % ("L", "A vs B", "chain vs B"))
rows = []
for ll in range(40):
    b = rdf(B / ("L%02d_st.f32" % ll))
    if b is None:
        break
    ab = rel(rdf(A / ("L%02d_st.f32" % ll)), b)
    cb = rel(rd_any(D / ("attn%02d_streams_out.bin" % ll)), b) if D is not None else None
    rows.append((ll, ab, cb))
    print("%3d %11s %11s" % (ll, "-" if ab is None else "%.3e" % ab,
                             "-" if cb is None else "%.3e" % cb))

nn = [r for r in rows if r[2] is not None]
if nn:
    print("\nchain vs B : mean %.3e  max %.3e at L%d" % (
        np.mean([r[2] for r in nn]), max(r[2] for r in nn), max(nn, key=lambda r: r[2])[0]))
mm = [r for r in rows if r[1] is not None]
if mm:
    print("A vs B     : mean %.3e  max %.3e at L%d   (SGLang against itself)" % (
        np.mean([r[1] for r in mm]), max(r[1] for r in mm), max(mm, key=lambda r: r[1])[0]))
