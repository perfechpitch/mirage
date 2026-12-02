"""The same ulp histogram, but only for elements whose magnitude is not near zero (where ulp explodes)."""
from pathlib import Path

import numpy as np
import torch as T

REF = Path("/tmp/dec_ref2/layers/step1/io")
RUN = Path("/opt/dlami/nvme/saboxu/runs/nodes_b.uebCiD/all")
for thr in (0.0, 0.25, 0.5):
    hist = np.zeros(5)
    tot = 0
    for r in range(8):
        d = T.load(RUN / f"attn00_rank{r}.pt", map_location="cpu")
        o = T.frombuffer(bytearray(d["buf.o_q"].numpy().tobytes()), dtype=T.bfloat16).float().numpy()
        g = T.frombuffer(Path(REF / f"L00_r{r:02d}_o_rope.bin").read_bytes(),
                         dtype=T.uint16).view(T.bfloat16).float().numpy()
        ex = ((np.abs(g).view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
        ulp = np.ldexp(1.0, (ex - 8).astype(np.int32))
        u = np.abs(o - g) / ulp
        keep = np.abs(g) >= thr * np.sqrt((g ** 2).mean())
        hist += np.histogram(u[keep], bins=[0, 0.1, 0.5, 1.5, 2.5, np.inf])[0]
        tot += int(keep.sum())
    print("|g| >= %.2f rms_rms  (%d values):" % (thr, tot))
    for name, n in zip(("<0.1", "0.1-0.5", "0.5-1.5", "1.5-2.5", ">2.5"), hist):
        print("   %-9s %5.1f%%" % (name, 100.0 * n / tot))
