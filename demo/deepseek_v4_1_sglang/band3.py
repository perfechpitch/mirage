"""Rank the candidates the only way three reference launches allow.

    python band3.py chain1 [chain2 ...]

Two launches give one band width and one distance per candidate, both noisy. Three give a distribution: the mean pairwise
distance among the reference launches is the width of the cloud, and a candidate's mean distance to those launches is
where it sits relative to it. A candidate whose mean distance is below the cloud's own mean pairwise distance is inside
the reference's run-to-run spread, and among candidates the one with the smaller mean is the closer one -- which is the
strongest end-to-end statement this fixture supports.

Reported per candidate: distance to each launch, the mean, and the mean divided by the cloud's mean pairwise distance.
"""
import sys
from pathlib import Path

import numpy as np

REFS = [Path(p) for p in ("/tmp/dec_ref2", "/tmp/dec_rep_a", "/tmp/dec_rep_b")]
CAND = [Path(p) for p in sys.argv[1:]]


def relrms(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()))


def logits(p):
    q = p / "layers/step1/logits.f32"
    return np.fromfile(q, np.float32) if q.exists() else None


L = [logits(r) for r in REFS]
keep = [i for i, v in enumerate(L) if v is not None]
print("reference launches: " + ", ".join(REFS[i].name for i in keep))
pw = [(relrms(L[i], L[j]), REFS[i].name, REFS[j].name) for n, i in enumerate(keep) for j in keep[n + 1:]]
for d, a, b in pw:
    print("  %-12s vs %-12s %.5f" % (a, b, d))
band = float(np.mean([d for d, _, _ in pw]))
print("  mean pairwise = %.5f   (this is the width of the cloud)\n" % band)

print("candidates:")
print("  %-24s %s %9s %9s" % ("", " ".join("%9s" % REFS[i].name[:9] for i in keep), "mean", "mean/band"))
for c in CAND:
    v = np.fromfile(c / "dump/logits.bin", np.float32) if (c / "dump/logits.bin").exists() else None
    if v is None:
        print("  %-24s (no logits)" % c.name)
        continue
    ds = [relrms(v, L[i]) for i in keep]
    m = float(np.mean(ds))
    print("  %-24s %s %9.5f %9.3f" % (c.name, " ".join("%9.5f" % d for d in ds), m, m / band))
