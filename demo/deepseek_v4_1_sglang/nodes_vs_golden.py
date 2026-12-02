"""One layer's graph tensors (DSV41_E2E_DUMP_NODES) against the golden's own attention IO.

    python nodes_vs_golden.py <nodes_dir> [layer]

Reads attn{ll}_rank{r}.pt / moe{ll}_rank{r}.pt, which hold the *graph* tensors (real dtype, still valid at the
end of the run) and compares the attention frame against /tmp/dec_ref2/layers/step1/io:
  w.o_q       RoPE-space o, per rank, bf16   <-> L{ll}_r{r}_o_rope.bin
  w.o_inv     after the inverse RoPE         <-> L{ll}_r{r}_o_inv.bin
  w.oa_q      act_quant(o)                   <-> L{ll}_r{r}_oa.bin
  w.wo_a_part the wo_a partial of the rank   <-> L{ll}_r{r}_y_part.bin
"""
import sys
from pathlib import Path

import numpy as np
import torch as T

N = Path(sys.argv[1])
LL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
IO = Path("/tmp/dec_ref2/layers/step1/io")
PAIRS = [("o_q", "o_rope"), ("o_inv", "o_inv"), ("oa_q", "oa"), ("wo_a_part", "y_part")]


def rel(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if x.size != y.size:
        return None
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def widen(b):
    """bf16 (or fp8 bytes) read as raw -> float32 by widening. Caller says which."""
    if b.dtype == np.uint16:
        return (b.astype(np.uint32) << 16).view(np.float32)
    return b


def get(d, suffix):
    for k, v in d.items():
        if k.split(".", 1)[-1] == suffix:
            return v
    return None


print("%-10s %-22s %9s %9s" % ("node", "golden", "relRMS", "r00 relRMS"))
for csuf, gsuf in PAIRS:
    tot = n = 0
    rows = []
    for r in range(8):
        p = N / ("attn%02d_rank%d.pt" % (LL, r))
        g = IO / ("L%02d_r%02d_%s.bin" % (LL, r, gsuf))
        if not p.exists() or not g.exists():
            continue
        d = T.load(p, map_location="cpu")
        v = get(d, csuf)
        if v is None:
            continue
        a = v.float().numpy().ravel()
        gb = np.fromfile(g, np.uint8)
        if v.dtype == T.bfloat16:
            gg = widen(np.frombuffer(gb.tobytes(), np.uint16))
        else:  # fp8 payload: widen through the e4m3 table by torch, so the bit pattern is exact
            n_ = gb.size
            gg = T.frombuffer(bytearray(gb.tobytes()), dtype=T.float8_e4m3fn).float().numpy().ravel()
        if gg.size != a.size:
            rows.append((r, None, gg.size, a.size))
            continue
        rd = rel(a, gg)
        rows.append((r, rd, gg.size, a.size))
    ok = [x[1] for x in rows if x[1] is not None]
    if ok:
        print("%-10s %-22s %9.2e %9.2e" % (csuf, gsuf, float(np.mean(ok)), ok[0]))
    else:
        print("%-10s %-22s   (no pair: %s)" % (csuf, gsuf, rows[:2]))
