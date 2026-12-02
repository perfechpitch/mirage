"""Which operand encodings does L0's tail actually use?

    python tail_operands.py [layer]

`bb` (the wo_a product) reproduces the reference's recorded `oa` to 1.399e-4, so the layout, the weights and wo_a
are all right; the row then comes out 8.1e-3 off, which is one bf16 ulp and too large to be an accumulation order.
The chain runs wo_b as an fp8 GEMM whose A operand is act_quant'd (e4m3, per 32-column group), and an fp64 model that
skips that quantization is *less* faithful than the chain -- which is exactly the ordering observed (chain 3.275e-3,
model 8.128e-3). This walks the candidate encodings of the two operands and reports which one reproduces the
reference's own row.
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

# o's own encoding into wo_a, and bb's encoding into wo_b
for o_name, o in (("o bf16", A.bf16(o_inv_ref)), ("o act_quant", A.act_quant(o_inv_ref, 32))):
    aq = o.reshape(A.GROUPS, A.HEADS // A.GROUPS * A.D)
    bb = np.stack([wa[g * A.OL:(g + 1) * A.OL] @ aq[g] for g in range(A.GROUPS)]).reshape(-1)
    for m_name, m in (("bb bf16", A.bf16(bb)), ("bb act_quant32", A.act_quant(bb, 32)),
                      ("bb act_quant128", A.act_quant(bb, 128))):
        y = A.bf16(wo_b @ m)
        R = A.bf16((comb.T @ rin) + post[:, None] * y[None, :])
        print("  %-13s %-15s row relRMS %.3e  bf16-identical %.1f%%" % (o_name, m_name, rel(R, rout),
                                                                       100 * np.mean(A.bf16(R) == A.bf16(rout))))
