"""Where the last 3.8% of L0 lives: which columns are >= 3 bf16 ulps from the reference.

    python l0_outliers.py [run] [layer]

At L0 the residual is 86.1% bit-identical to the reference and 0.64 ulp on average, but 3.8% of the elements are 3 or
more ulps out -- an outlier tail too heavy for a uniform accumulation-order difference, so it is worth knowing whether
it is spread or concentrated. Column position is the informative axis: the mHC streams are 4 x 5120, the attention's
wo_b output and the MoE are different producers, so a block of columns that is worse than its neighbours names the
stage.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_default.L3GhzV") / "dump"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 0
G = Path("/tmp/dec_ref2/layers/step1")
HID = 5120


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


ours = rd_bf16(RUN / ("attn%02d_streams_out.bin" % L)).reshape(4, HID)
gold = np.fromfile(G / ("L%02d_st.f32" % L), np.float32).reshape(4, HID)

e = np.floor(np.log2(np.maximum(np.abs(ours), np.abs(gold)).astype(np.float64)))
ulp = np.ldexp(1.0, e.astype(int) - 7)
d = np.abs(ours.astype(np.float64) - gold.astype(np.float64)) / ulp
print("L%d: %.1f%% identical, mean %.2f ulp, %.1f%% at >=3" % (L, 100 * (d < 0.5).mean(), d.mean(), 100 * (d >= 2.5).mean()))

print("\nby stream (the 4 mHC rows):")
for k in range(4):
    print("  stream %d  identical %5.1f%%   mean %.2f   >=3 ulp %5.1f%%"
          % (k, 100 * (d[k] < 0.5).mean(), d[k].mean(), 100 * (d[k] >= 2.5).mean()))

print("\nby 640-column block (8 blocks over 5120):")
for b in range(8):
    s = slice(b * 640, (b + 1) * 640)
    print("  cols %4d-%4d  identical %5.1f%%   mean %.2f   >=3 ulp %5.1f%%"
          % (s.start, s.stop - 1, 100 * (d[:, s] < 0.5).mean(), d[:, s].mean(), 100 * (d[:, s] >= 2.5).mean()))

print("\nby 32-column group, the worst 8 of 160:")
g = d.reshape(4, 160, 32)
score = np.array([[100 * (g[k, j] >= 2.5).mean() for j in range(160)] for k in range(4)])
flat = [(score[k, j], k, j) for k in range(4) for j in range(160)]
for s, k, j in sorted(flat, reverse=True)[:8]:
    print("  stream %d  cols %4d-%4d   %.1f%% at >=3 ulp" % (k, 32 * j, 32 * j + 31, s))
print("\n  the >=3 ulp elements are %s" % (
    "spread over the row" if np.abs(score - score.mean()).max() < 3 * score.std() else
    "concentrated in specific column groups"))
