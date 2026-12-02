"""Does the patch move the trajectory's NORM, or only its direction?

    python norm_track.py runA runB [runC]

Chaotic divergence keeps the residual stream's norm: two runs of the same code whose layers are 7e-2 apart have norms
within a fraction of a percent of each other, because the error is spread over 7000+ directions. A systematic change
in amplitude -- the kind that shows up as a best-fit scale of 0.96 on the logits -- instead walks the norm away from
the reference layer after layer. So the norm of `x_out` per layer, for each run and for the golden, says which of the
two happened.
"""
import sys

import numpy as np

RUNS = sys.argv[1:]
G = "/tmp/dec_ref2/layers/step1"
HID = 7168


def nrm(path):
    v = (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32)
    return float(np.sqrt((v.astype(np.float64) ** 2).mean()))


print("  L   %-12s" % " ".join("%11s" % r.split("/")[-2][:11] for r in RUNS), "   golden")
rows = []
for L in range(40):
    vals = []
    for r in RUNS:
        try:
            vals.append(nrm(f"{r}/dump/attn{L:02d}_x_out.bin"))
        except FileNotFoundError:
            vals.append(float("nan"))
    g = None
    for nm in (f"L{L:02d}_x.f32", f"L{L:02d}_st.f32", f"L{L:02d}.f32"):
        try:
            g = nrm(f"{G}/{nm}")
            break
        except FileNotFoundError:
            pass
    rows.append(vals)
    print("  %2d  %s   %8.4f" % (L, " ".join("%11.5f" % v for v in vals), g if g else float("nan")))

a = np.array(rows)
print("\n  last layer, ratio to the first run: %s"
      % " ".join("%.5f" % (a[39, i] / a[39, 0]) for i in range(1, len(RUNS))))
print("  max |ratio - 1| over layers 8..39:  %s"
      % " ".join("%.5f" % np.abs(a[8:, i] / a[8:, 0] - 1).max() for i in range(1, len(RUNS))))
