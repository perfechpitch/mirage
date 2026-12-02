"""L0's residual hides the attention's error behind the mix; this divides it out.

    python y_from_row.py [run] [layer]

`l0_outliers.py` shows all of L0's residual error in stream 3: streams 0 and 1 are 98% bit-identical and stream 2 is
100%, because their post coefficients are 7.0e-4, 4.8e-4 and 2.5e-9 -- their rows are essentially comb . R alone, and R
is the golden's own input bytes. Only stream 3 has a real post coefficient (0.1362), so only stream 3 carries y.

That makes the residual a diluted measurement: rel(stream3) is rel(y) times 0.1362|y| / |R'[3]|. Inverting the mix
recovers what the attention sublayer itself is off by, which is the number the layer ladder wants:

    y = (R'[3] - sum_j comb[j][3] R[j]) / post[3]

The comb part is identical for both sides (same R bytes, same coefficients -- verified bit-identical in 13.aa), so the
difference of the two y is just the difference of the two rows over post[3], and the comparison needs no model.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_default.L3GhzV") / "dump"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 0
G = Path("/tmp/dec_ref2/layers/step1")
HID = 5120

post = np.fromfile(G / ("L%02d_ct_post.f32" % L), np.float32).astype(np.float64)
comb = np.fromfile(G / ("L%02d_ct_comb.f32" % L), np.float32).astype(np.float64).reshape(4, 4)
rin = np.fromfile(G / ("L%02d_in.f32" % L), np.float32).reshape(4, HID).astype(np.float64)


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


ours = rd_bf16(RUN / ("attn%02d_streams_out.bin" % L)).reshape(4, HID).astype(np.float64)
gold = np.fromfile(G / ("L%02d_st.f32" % L), np.float32).reshape(4, HID).astype(np.float64)

k = 3
base = comb[:, k] @ rin                      # identical for both sides: same R, same coefficients
y_ref = (gold[k] - base) / post[k]
y_our = (ours[k] - base) / post[k]

rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))   # noqa: E731
print("L%d, stream %d (post %.6f):" % (L, k, post[k]))
print("  |y|                     %.4f" % np.linalg.norm(y_ref))
print("  stream 3 relRMS         %.4e   <- what the band comparison reports"
      % rel(ours[k], gold[k]))
print("  the attention's y       %.4e   <- the same, divided by post[3]'s dilution" % rel(y_our, y_ref))
print("  dilution factor         %.2f" % (rel(y_our, y_ref) / rel(ours[k], gold[k])))

# and per 32-column group of y, in case it is local
d = np.abs(y_our - y_ref) / (np.abs(y_ref) + 1e-30)
g = d.reshape(160, 32).mean(1)
print("\n  worst 6 of y's 160 column groups (mean relative error):")
for j in np.argsort(-g)[:6]:
    print("    cols %4d-%4d   %.3e" % (32 * j, 32 * j + 31, g[j]))
print("  median group %.3e, spread across groups %.2fx" % (np.median(g), g.max() / max(np.median(g), 1e-30)))
