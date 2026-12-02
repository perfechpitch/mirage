"""Recover the reference's own sublayer output y from its four recorded rows, then ask the tail about it.

    python solve_y.py [layer]

R'[k] = post[k] y + sum_j comb[j][k] R[j] holds per column, so each of the four recorded rows is one equation in the
same unknown y: y = (R'[k] - comb[:, k] . R) / post[k]. Three of the four have a usable post (the third is 2.5e-9), so
y is recovered three ways and their agreement is a check on the mix and the coefficients at once.

With y in hand the tail stops being a model of the reference and becomes a measurement: the reference's own y goes
through wo_b, the reference's own o goes through the same tail, and the distance between the two is what this stage
contributes to the layer's row -- separately from what the attention core contributes.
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

ys = {}
for k in range(4):
    if post[k] < 1e-6:
        continue
    ys[k] = (rout[k] - comb[:, k] @ rin) / post[k]
ks = sorted(ys)
print("y recovered from rows %s; the three agree to:" % ks)
for a, b in zip(ks, ks[1:]):
    print("  row%d vs row%d  relRMS %.3e" % (a, b, rel(ys[a], ys[b])))
y_true = np.mean([ys[k] for k in ks], 0)

wa = np.concatenate([A.deq(p + "wo_a", (g * A.OL, (g + 1) * A.OL)) for g in range(A.GROUPS)])
wo_b = A.deq(p + "wo_b")
o_inv_ref = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_inv.bin") for r in range(8)]).reshape(-1, A.D)


def tail_y(o_inv):
    aq = o_inv.reshape(A.GROUPS, A.HEADS // A.GROUPS * A.D)
    bb = np.stack([wa[g * A.OL:(g + 1) * A.OL] @ aq[g] for g in range(A.GROUPS)]).reshape(-1)
    return wo_b @ A.bf16(bb)


y_model = tail_y(o_inv_ref)
print("\nthe reference's own y, recovered: |y| %.4f" % np.linalg.norm(y_true))
print("  the reference's own o through this tail: relRMS %.3e  (bf16-identical %.1f%%)"
      % (rel(y_model, y_true), 100 * np.mean(A.bf16(y_model) == A.bf16(y_true))))
print("  the same from its o_rope with our inverse rotation: relRMS %.3e"
      % rel(tail_y(A.rope(np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_rope.bin") for r in range(8)])
                          .reshape(-1, A.D), pos, inverse=True)), y_true))
print("  for scale, the chain's whole row against the reference's: 3.275e-3")
