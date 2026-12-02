"""Walk L0's attention tail stage by stage against the reference's own recorded ones.

    python tail_stages.py [layer]

`residual_ulp.py` puts 83.8% of L0's residual stream bit-identical to the reference's, and `l0_last_bit.py` shows the
mHC coefficients agree to the bit, so what is left is the arithmetic between the attention core and the mixing. The
reference dumps each stage of it -- the head output in rope space, the de-rotated head output, the wo_a product -- so
each can be checked on its own instead of only at the end, and a stage that reproduces in fp64 from the reference's own
recorded input while the kernel's does not is the stage whose accumulation order is different.

  o_rope -> o_inv     the inverse rotation (a formula, no accumulation: should be exact)
  o_inv  -> oa        wo_a: o_inv . wo_a^T, fp32 over 5120 columns
  oa     -> y         wo_b: oa . wo_b^T
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = 31906
G = Path("/tmp/dec_ref2/layers/step1")


def rd16(path):
    u = np.fromfile(path, np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def rel(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.size != y.size:
        return None
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


st = {}
for nm in ("o_rope", "o_inv", "oa"):
    st[nm] = np.concatenate([rd16(G / "io" / ("L%02d_r%02d_%s.bin" % (L, r, nm))) for r in range(8)])
print("stages: " + "  ".join("%s %d" % (k, v.size) for k, v in st.items()))

# 1. the inverse rotation: o_inv versus the reference's own o_rope de-rotated in fp64
mine = A.rope(st["o_rope"].reshape(-1, A.D), pos, inverse=True).reshape(-1)
print("\no_inv, reference's own o_rope de-rotated in fp64: relRMS %.3e  (identical %.1f%%)"
      % (rel(mine, st["o_inv"]), 100 * np.mean(mine == st["o_inv"])))

# 2. wo_a: the reference's oa versus its own o_inv through the weights, fp64
wo_a = A.deq("layers.%d.attn.wo_a" % L)
print("wo_a %s   oa %d   |o_inv| %.4f  |oa| %.4f" % (tuple(wo_a.shape), st["oa"].size,
                                                     np.linalg.norm(st["o_inv"]), np.linalg.norm(st["oa"])))
n = st["oa"].size
if n % wo_a.shape[0] == 0:
    rows = n // wo_a.shape[0]
    mine = (st["o_inv"].reshape(rows, -1) @ wo_a.T).reshape(-1)
    print("oa from the reference's own o_inv in fp64:        relRMS %.3e" % rel(mine, st["oa"]))
    # and where our kernel sits: it is not dumped per rank (aliased slots), so compare bf16 stores instead
    print("  oa bf16-rounded, same quantity:                  identical %.1f%%"
          % (100 * np.mean(A.bf16(mine) == A.bf16(st["oa"]))))
