"""My fp64 model of the layer skips two roundings the real chain does: every fp8 GEMM quantizes its A operand
(act_quant, 32-column e4m3 groups) and every GEMM writes bf16.

    python model_round.py [layer] [run]

golden and the chain agree with each other far better than either agrees with a model that skips those roundings
(6.8e-3 and 7.9e-3 against 5.2e-3 between them), which is what a shared operand encoding looks like. This walks a
ladder -- none of them, the q path, the k path, both -- and prints each model version's distance to the golden and
to the chain. The right model is the one that is close to both, and then whatever is left of chain-vs-golden is
arithmetic rather than encoding.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang")
import attn64 as A  # noqa: E402

L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
RUN = sys.argv[2] if len(sys.argv) > 2 else "/opt/dlami/nvme/saboxu/runs/e2e40_rep.yFRCps"
pos = 31906
p = f"layers.{L}.attn."
G = f"{A.PRE}/layers/step1"


def resid(name):
    return np.fromfile(f"{G}/{name}.f32", np.float32).reshape(4, A.HID).astype(np.float64)


if L == 0:
    pre, rin = np.array([1.0, 0, 0, 0]), resid("L00_in")
else:
    pre = np.fromfile("/tmp/chain40/moe%d_coef.bin" % (L - 1), np.float32).reshape(-1, 32)[0][:4].astype(np.float64)
    rin = resid(f"{G}/L{L:02d}_eg_y.f32") if os.path.exists(f"{G}/L{L:02d}_eg_y.f32") else resid(f"{G}/L{L-1:02d}_mpost")

xn = A.rms(pre @ rin, A.read(f"layers.{L}.attn_norm.weight").double().numpy())
rows = A.pool_row(L, pos)
assert rows[-1] is None
sink = A.read(p + "attn_sink").double().numpy()


def rd16(path):
    return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


gold = np.stack([rd16(f"{G}/io/L{L:02d}_r{r:02d}_o_rope.bin") for r in range(8)]).reshape(-1)
ch = np.stack([rd16(f"{RUN}/dump/attn{L:02d}_buf_o_q{'' if r == 0 else '_r%d' % r}.bin") for r in range(8)]) \
    .reshape(-1)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)   # noqa: E731


def model(aq_x=False, aq_qr=False, aq_k=False, q_after=True):
    """The layer in fp64, with act_quant on the named GEMM inputs (and the bf16 output of each GEMM)."""
    x = A.act_quant(xn, 32) if aq_x else xn
    qr = A.rms(A.deq(p + "wq_a") @ x, A.read(p + "q_norm.weight").double().numpy())
    qri = A.act_quant(qr, 32) if aq_qr else qr
    q = A.rope((A.deq(p + "wq_b") @ qri).reshape(A.HEADS, A.D), pos)
    ki = A.act_quant(xn, 32) if aq_k else xn
    k = A.rms(A.deq(p + "wkv") @ ki, A.read(p + "kv_norm.weight").double().numpy())
    k_now = A.act_quant(A.rope(k, pos), 32)
    kv = np.stack([k_now if r is None else r for r in rows])
    s = (q @ kv.T) / np.sqrt(A.D)
    m = s.max(1)
    e = np.exp(s - m[:, None])
    return ((e @ kv) / (e.sum(1) + np.exp(sink - m))[:, None]).reshape(-1)


ladder = [("nothing quantized", dict()),
          ("x -> act_quant (both GEMMs)", dict(aq_x=True)),
          ("q_norm -> act_quant", dict(aq_qr=True)),
          ("all three", dict(aq_x=True, aq_qr=True, aq_k=True))]
print("layer %d" % L)
print("  %-30s %10s %10s" % ("", "vs golden", "vs chain"))
print("  %-30s %10.3e %10.3e" % ("golden vs chain", rel(gold, ch), 0.0))
for nm, kw in ladder:
    o = model(**kw)
    print("  %-30s %10.3e %10.3e" % (nm, rel(o, gold), rel(o, ch)))
