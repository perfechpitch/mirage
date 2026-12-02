"""The reference against itself, on the number the goal is measured on.

    python ref_self.py A B [C]

Two independent launches of the same SGLang config on the same fixture (row 0, position 31906). This is the floor the
chain's end-to-end number has to be read against: `relRMS(logits, golden) / relRMS(golden, golden')` is 1.0 when the
chain is exactly as far from the reference as the reference is from itself.

Also reports the layer rows where both runs have one, so the same ratio can be formed per layer: a layer where the two
references agree bit for bit is a layer whose gap is deterministic and therefore fixable, and a layer where they do not
is measuring a band, not an error.
"""
import sys
from pathlib import Path

import numpy as np

RUNS = [Path(p) for p in sys.argv[1:]]
if len(RUNS) < 2:
    raise SystemExit("usage: ref_self.py A B [C]")


def relrms(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def f32(p):
    return np.fromfile(p, np.float32) if p.exists() else None


print("== logits")
base = None
for i, r in enumerate(RUNS):
    v = f32(r / "layers/step1/logits.f32")
    if v is None:
        print("  %s: missing" % r)
        continue
    if base is None:
        base = v
        print("  %-16s |logits| %.2f  argmax %d" % (r.name, np.linalg.norm(v.astype(np.float64)), int(v.argmax())))
    else:
        print("  %-16s vs %s: relRMS %.5f  argmax %d/%d %s"
              % (r.name, RUNS[0].name, relrms(v, base), int(v.argmax()), int(base.argmax()),
                 "same" if v.argmax() == base.argmax() else "DIFFERENT"))

print("\n== per-layer rows (st), A vs B")
A, B = RUNS[0] / "layers/step1", RUNS[1] / "layers/step1"
n_same = 0
for L in range(40):
    a, b = f32(A / ("L%02d_st.f32" % L)), f32(B / ("L%02d_st.f32" % L))
    if a is None or b is None:
        continue
    same = np.array_equal(a, b)
    n_same += same
    print("  L%02d  %s" % (L, "identical" if same else "%.4e" % relrms(a, b)))
print("\n  %d of 40 layer rows bit-identical between the two launches" % n_same)
