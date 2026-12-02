"""L0's tail, isolated and pinned down: which bf16 store the row passes through on its way out.

    python tail_floor.py [layer]

The chain's L0 residual is 3.275e-3 from the reference's while the reference is bit-identical to itself at L0/L1, so
that gap is deterministic and it is the only place left where a number can still be called an error. Feeding the
reference's own recorded `o` through the tail in fp64 isolates it: whatever this reproduces of the reference's row, the
rest is `o`.

The tail is o -> wo_a (bf16 out) -> wo_b -> the mHC mix R'[k] = post[k] y + sum_j comb[j][k] R[j] (bf16 out). Two
stores in it are candidates for a rounding the model can get wrong -- the wo_a output and y itself -- so both variants
are printed; the one that reproduces the reference's row is what the chain must already be doing, and the residual it
leaves is the floor of this stage.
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


def run(o_inv, mid_bf16=True, y_bf16=True):
    aq = o_inv.reshape(A.GROUPS, A.HEADS // A.GROUPS * A.D)
    bb = np.stack([wa[g * A.OL:(g + 1) * A.OL] @ aq[g] for g in range(A.GROUPS)]).reshape(-1)
    if mid_bf16:
        bb = A.bf16(bb)
    y = wo_b @ bb
    if y_bf16:
        y = A.bf16(y)
    R = np.empty((4, A.HID))
    for k in range(4):
        R[k] = A.bf16(post[k] * y + comb[:, k] @ rin)
    return R


o_rope = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_rope.bin") for r in range(8)]).reshape(-1, A.D)
o_inv_ref = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_inv.bin") for r in range(8)]).reshape(-1, A.D)
oa_ref = np.concatenate([rd16(f"{G}/io/L{L:02d}_r{r:02d}_oa.bin") for r in range(8)])

aq = o_inv_ref.reshape(A.GROUPS, A.HEADS // A.GROUPS * A.D)
bb = np.stack([wa[g * A.OL:(g + 1) * A.OL] @ aq[g] for g in range(A.GROUPS)]).reshape(-1)
print("L%d  wo_a product: reference's own o_inv through the weights, bf16-rounded, vs its recorded oa: %.3e"
      % (L, rel(A.bf16(bb), oa_ref)))

print("\nL%d  the reference's row reproduced from its own o, over the two candidate stores:" % L)
print("  %-34s %10s %10s" % ("", "relRMS", "bf16 same"))
for mid in (True, False):
    for yb in (True, False):
        r = run(o_inv_ref, mid, yb)
        print("  wo_a out %-4s  y %-4s  from o_inv %10.3e %9.1f%%"
              % ("bf16" if mid else "fp64", "bf16" if yb else "fp64", rel(r, rout),
                 100 * np.mean(A.bf16(r) == A.bf16(rout))))
        r = run(A.rope(o_rope, pos, inverse=True), mid, yb)
        print("  wo_a out %-4s  y %-4s  from o_rope%10.3e %9.1f%%"
              % ("bf16" if mid else "fp64", "bf16" if yb else "fp64", rel(r, rout),
                 100 * np.mean(A.bf16(r) == A.bf16(rout))))
