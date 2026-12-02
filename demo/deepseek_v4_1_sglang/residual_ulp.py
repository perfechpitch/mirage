"""Is the L0/L1 gap one bf16 rounding, or arithmetic underneath it?

    python residual_ulp.py [run] [layers]

Both sides store the residual stream as bf16 -- ours in the dump, the reference's in its own tensors, dumped as f32. If
`L00_st.f32`'s values are exactly on the bf16 grid, then the two sides are two roundings of nearly the same pre-value,
and the question "how far apart" has a different answer than a relative error: either they land on the same grid point
or they are a whole ulp apart because the pre-value sat on a rounding boundary. This prints, per layer, the fraction
that is bit-identical, the ulp histogram of the rest, and -- as a control -- the same histogram after rounding both
sides to bf16 first, which must be 100% identical if the only difference is the store.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_knew2.HyDrza") / "dump"
LS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
G = Path("/tmp/dec_ref2/layers/step1")


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


def to_bf16(x):
    """Round fp32 to the bf16 grid (nearest even), returned as fp32."""
    u = np.asarray(x, np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    return (u & np.uint32(0xFFFF0000)).view(np.float32)


for L in LS:
    ours = rd_bf16(RUN / ("attn%02d_streams_out.bin" % L))
    gold = np.fromfile(G / ("L%02d_st.f32" % L), np.float32)
    if ours.size != gold.size:
        print("layer %d: %d vs %d elements, not comparable" % (L, ours.size, gold.size))
        continue
    ongrid = float(np.mean(to_bf16(gold) == gold))
    same = ours == gold
    # bf16 ulp distance: the exponent of the larger magnitude gives the spacing of the binade
    e = np.floor(np.log2(np.maximum(np.abs(ours), np.abs(gold)).astype(np.float64)))
    ulp = np.ldexp(1.0, e.astype(int) - 7)
    d = np.abs(ours.astype(np.float64) - gold.astype(np.float64)) / ulp
    hist = [(d < 0.5).mean(), ((d >= 0.5) & (d < 1.5)).mean(), ((d >= 1.5) & (d < 2.5)).mean(), (d >= 2.5).mean()]
    print("layer %d  reference's row on the bf16 grid: %5.1f%%   identical: %5.1f%%   "
          "ulps <0.5 / 1 / 2 / >=3: %5.1f%% %5.1f%% %5.1f%% %5.1f%%   mean %.2f"
          % (L, 100 * ongrid, 100 * same.mean(), *(100 * h for h in hist), d.mean()))
    # control: what the gap would be if the reference's row were stored bf16 as ours is
    both = to_bf16(gold) == ours
    print("        after rounding the reference to bf16: identical %5.1f%% (so %.1f%% of the gap survives the store)"
          % (100 * both.mean(), 100 * (1 - both.mean())))
