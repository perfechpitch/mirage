"""Which (head, column block) are the elements that differ from the golden by >= 1.5 bf16 ulp?"""
from pathlib import Path

import numpy as np
import torch as T

REF = Path("/tmp/dec_ref2/layers/step1/io")
RUN = Path("/opt/dlami/nvme/saboxu/runs/nodes_b.uebCiD/all")
D, HEADS = 512, 8
bad = np.zeros((HEADS, D // 32))
cnt = np.zeros((HEADS, D // 32))
for r in range(8):
    d = T.load(RUN / f"attn00_rank{r}.pt", map_location="cpu")
    o = T.frombuffer(bytearray(d["buf.o_q"].numpy().tobytes()), dtype=T.bfloat16).float().numpy().reshape(HEADS, D)
    g = T.frombuffer(Path(REF / f"L00_r{r:02d}_o_rope.bin").read_bytes(),
                     dtype=T.uint16).view(T.bfloat16).float().numpy().reshape(HEADS, D)
    ex = ((np.abs(g).view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 127
    ulp = np.ldexp(1.0, (ex - 7).astype(np.int32))
    u = np.abs(o - g) / ulp
    big = np.abs(g) >= 0.25 * np.sqrt((g ** 2).mean())
    for h in range(HEADS):
        for c in range(D // 32):
            sl = slice(c * 32, (c + 1) * 32)
            k = big[h, sl]
            bad[h, c] += float((u[h, sl][k] >= 1.5).sum())
            cnt[h, c] += float(k.sum())
print("fraction of elements off by >=1.5 ulp, per head row and 32-column block (percent):")
print("      " + " ".join("%4d" % (c * 32) for c in range(D // 32)))
for h in range(HEADS):
    print("h%d   " % h + " ".join("%4.0f" % (100.0 * bad[h, c] / max(cnt[h, c], 1)) for c in range(D // 32)))
print("\nby column block, all heads: " + " ".join(
    "%d:%2.0f%%" % (c * 32, 100.0 * bad[:, c].sum() / max(cnt[:, c].sum(), 1)) for c in range(D // 32)))
print("by head, all columns:       " + " ".join(
    "h%d:%.0f%%" % (h, 100.0 * bad[h].sum() / max(cnt[h].sum(), 1)) for h in range(HEADS)))
