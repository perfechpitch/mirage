"""At L0 and L1 the reference is bit-identical to itself, so the gap there is deterministic and decomposable.

    python l0_fork.py [run] [layers]

`band_layers.py` compares `attn{ll}_streams_out` against the reference's `L{ll}_st.f32`, which is the layer's output --
attention and MoE both included. This splits it: the post-attention streams against whichever reference row is the
post-attention one, and the layer output against the reference's own, so the MoE's own contribution to the gap can be
read as the part the post-attention row does not already explain.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_knew2.HyDrza") / "dump"
LS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
G = Path("/tmp/dec_ref2/layers/step1")


def rel(x, y):
    if x is None or y is None or x.size != y.size:
        return None
    return float(np.linalg.norm(x.astype(np.float64) - y) / np.linalg.norm(y))


def rd_any(p):
    if not p.exists():
        return None
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


def g(name):
    return np.fromfile(G / name, np.float32) if (G / name).exists() else None


for L in LS:
    print("layer %d" % L)
    for slot in ("attn", "moe"):
        v = rd_any(RUN / ("%s%02d_streams_out.bin" % (slot, L)))
        print("  %-24s" % ("%s_streams_out" % slot), end="")
        for cand in (f"L{L:02d}_st.f32", f"L{L:02d}_apost.f32", f"L{L:02d}_mpost.f32",
                     f"L{L:02d}_apost_x.f32", f"L{L:02d}_mpost_x.f32"):
            r = rel(v, g(cand))
            print("  %s %s" % (cand.split("_", 1)[1][:-4], "-" if r is None else "%.3e" % r), end="")
        print()
    # the MoE's own y: the delta between the two slots, on each side
    a, m = rd_any(RUN / ("attn%02d_streams_out.bin" % L)), rd_any(RUN / ("moe%02d_streams_out.bin" % L))
    if a is not None and m is not None:
        print("  chain's own MoE delta |moe_streams - attn_streams| = %.4f (row norm %.4f)"
              % (np.linalg.norm((m - a).astype(np.float64)), np.linalg.norm(m.astype(np.float64))))
