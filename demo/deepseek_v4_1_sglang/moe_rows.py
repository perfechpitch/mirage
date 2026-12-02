"""Is golden L{ll}_mpost really the MoE post's streams? And what is the MoE's own output x?

The mHC post is R'[k] = post[k] * x + sum_j comb[j][k] R[j] (hc_post.cuh), so every recorded row can be inverted for the
x that made it. Validating that inversion on the attention rows (where L{ll}_apost_x is also recorded) fixes the comb
orientation; then the same inversion on L{ll}_mpost either reproduces L{ll}_mpost_x or shows the row is something else.
"""
import argparse
from pathlib import Path

import torch as T

A = argparse.ArgumentParser()
A.add_argument("--ref", default="/tmp/dec_ref2/layers/step1")
A.add_argument("--layers", type=int, default=5)
a = A.parse_args()
REF, HC, HID = Path(a.ref), 4, 5120


def f32(n):
    return T.frombuffer(bytearray((REF / n).read_bytes()), dtype=T.float32).float()


def rel(x, y):
    return float((x.reshape(-1) - y.reshape(-1)).norm() / y.reshape(-1).norm())


def invert(rout, rin, post, comb, transpose):
    """x = (R' - comb^T R) / post, stream by stream, on the stream with the largest post."""
    R = rin.reshape(HC, HID).double()
    R2 = rout.reshape(HC, HID).double()
    C = comb.reshape(HC, HC).double()
    C = C.T if transpose else C          # C[j][k] with the summary's convention
    k = int(post.abs().argmax())
    x = (R2[k] - C[:, k] @ R) / post[k].double()
    return x, k


for ll in range(a.layers):
    post = f32(f"L{ll:02d}_ct_post.f32")
    comb = f32(f"L{ll:02d}_ct_comb.f32")
    rin, ap = f32(f"L{ll:02d}_in.f32"), f32(f"L{ll:02d}_apost.f32")
    ax = f32(f"L{ll:02d}_apost_x.f32")
    line = "L%02d post %s" % (ll, [round(float(v), 4) for v in post])
    for tr in (False, True):
        x, k = invert(ap, rin, post, comb, tr)
        line += " | attn inv(transpose=%d) vs apost_x %.3e" % (tr, rel(x, ax.double()))
    print(line)
    mp = REF / f"L{ll:02d}_mpost.f32"
    mx = REF / f"L{ll:02d}_mpost_x.f32"
    if mp.exists() and mx.exists():
        m, mxv = f32(f"L{ll:02d}_mpost.f32"), f32(f"L{ll:02d}_mpost_x.f32")
        for tr in (False, True):
            x, k = invert(m, ap, post, comb, tr)
            print("      moe  inv(transpose=%d) vs mpost_x %.3e  (stream %d)   |mpost_x| %.3f"
                  % (tr, rel(x, mxv.double()), k, float(mxv.norm())))
        # and the other reading: mpost is the row the next layer's attention reads
        nxt = REF / f"L{ll + 1:02d}_in.f32"
        if nxt.exists():
            print("      mpost vs L%02d_in %.3e   apost vs L%02d_in %.3e"
                  % (ll + 1, rel(m, f32(f"L{ll + 1:02d}_in.f32")), ll + 1,
                     rel(ap, f32(f"L{ll + 1:02d}_in.f32"))))
