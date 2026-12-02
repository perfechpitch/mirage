"""End-to-end logits against SGLang's own: relative RMS, best scale, residual after scale, argmax."""
import sys

import numpy as np

G = np.fromfile("/tmp/dec_ref2/layers/step1/logits.f32", np.float32).astype(np.float64)
for p in sys.argv[1:]:
    x = np.fromfile(p, np.float32).astype(np.float64)
    assert x.size == G.size, (p, x.size)
    # The least-squares scale of G onto x is a = (x.G)/(G.G): that minimises ||x - a G||. (x.G)/(x.x) is
    # the other direction -- the coefficient expressing x in units of G -- and using it makes the "residual
    # after scaling" larger than the unscaled error, i.e. visibly not a minimum.
    a = float(x @ G / (G @ G))
    print("%-64s relRMS %.5f  scale %.6f  resid %.5f  argmax %d/%d  |l| %.2f"
          % (p.replace("/opt/dlami/nvme/saboxu/runs/", ""), np.linalg.norm(x - G) / np.linalg.norm(G), a,
             np.linalg.norm(x - a * G) / np.linalg.norm(G), int(x.argmax()), int(G.argmax()), float(np.linalg.norm(x))))
