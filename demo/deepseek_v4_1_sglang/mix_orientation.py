"""The mHC mix's orientation, settled: R'[k] = post[k] y + sum_j comb[?][k] R[j].

    python mix_orientation.py [layer]

The tail reproduces the reference's own wo_a product to 1.399e-4 from its own o, but the row it builds is 8.1e-3 off --
the size of one bf16 ulp, which is the signature of a mix that mixes the right numbers in the wrong pairs. `ct_comb` is
recorded [4][4] and the two readings (comb[j][k] and comb[k][j]) only differ if the matrix is not symmetric, so both
are computed, along with which one the reference's own four rows satisfy.
"""
import sys

import numpy as np

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = 31906
p = "layers.%d.attn." % L
G = A.PRE + "/layers/step1"


def rd16(path):
    u = np.fromfile(path, np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def rel(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


post = np.fromfile(f"{G}/L{L:02d}_ct_post.f32", np.float32).astype(np.float64)
comb = np.fromfile(f"{G}/L{L:02d}_ct_comb.f32", np.float32).astype(np.float64).reshape(4, 4)
rin = np.fromfile(f"{G}/L{L:02d}_in.f32", np.float32).reshape(4, A.HID).astype(np.float64)
rout = np.fromfile(f"{G}/L{L:02d}_apost.f32", np.float32).reshape(4, A.HID).astype(np.float64)

wa = np.concatenate([A.deq(p + "wo_a", (g * A.OL, (g + 1) * A.OL)) for g in range(A.GROUPS)])
wo_b = A.deq(p + "wo_b")
o_inv_ref = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_inv.bin") for r in range(8)]).reshape(-1, A.D)

aq = o_inv_ref.reshape(A.GROUPS, A.HEADS // A.GROUPS * A.D)
bb = A.bf16(np.stack([wa[g * A.OL:(g + 1) * A.OL] @ aq[g] for g in range(A.GROUPS)]).reshape(-1))
y = A.bf16(wo_b @ bb)

print("comb recorded as [4][4]:\n%s\n  symmetric: %s" % (np.array2string(comb, precision=6), np.allclose(comb, comb.T)))
print("post %s\n" % np.array2string(post, precision=6))

print("  %-26s %10s %10s" % ("", "relRMS", "bf16 same"))
for nm, M in (("comb[j][k] (columns)", comb), ("comb[k][j] (rows)", comb.T)):
    for yn, yy in (("y as is", y), ("no y (post*rin only)", None)):
        R = np.empty((4, A.HID))
        for k in range(4):
            R[k] = A.bf16(post[k] * yy + M[:, k] @ rin) if yy is not None else A.bf16(post[k] * (M[:, k] @ rin))
        print("  %-26s %10.3e %9.1f%%" % (nm + (", " + yn if yy is None else ""), rel(R, rout),
                                           100 * np.mean(A.bf16(R) == A.bf16(rout))))

# and what the mix has to multiply: is rin really the row it mixes? solve for the 4x4 that maps rin to rout - post*y
import itertools  # noqa: E402,F401
res = rout - post[None, :] * y[None, :]          # [4, HID] = comb^T rin  (4x4 times 4xHID)
Mfit, *_ = np.linalg.lstsq(rin.T, res.T, rcond=None)
print("\n  the 4x4 that maps the recorded rin to (rout - post*y), fitted:\n%s"
      % np.array2string(Mfit.T, precision=6))
print("  it differs from the recorded comb[j][k] by relRMS %.3e, from comb[k][j] by %.3e"
      % (rel(Mfit.T, comb), rel(Mfit.T, comb.T)))
