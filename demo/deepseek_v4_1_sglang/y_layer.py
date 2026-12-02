"""Recover the attention sublayer's y from the reference's own rows, on whichever stream is best conditioned.

    python y_layer.py [run] [layer ...]

R'[k] = post[k] y + sum_j comb[j][k] R[j], so y = (R'[k] - comb[:,k] . R) / post[k] for every k with a usable post.
The four post coefficients vary by orders of magnitude between layers -- L0's largest is 0.1362 in stream 3, L1's is
0.1916 in stream 0, L3's is 0.2020 in stream 1 -- so the stream to divide out is the one with the largest post, and the
others are reported as a cross-check (they must agree; the comb part is identical on both sides because it is built from
the golden's own input bytes and coefficients).

What comes out is the sublayer's own error with no model in between: the number the layer ladder wants, and the one to
compare across configurations.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_default.L3GhzV") / "dump"
LS = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2,3,4,5,6,7").split(",")]
G = Path("/tmp/dec_ref2/layers/step1")
HID = 5120


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


print("  %3s %7s %11s %11s %11s" % ("L", "post", "residual", "y (sublayer)", "dilution"))
for L in LS:
    try:
        post = np.fromfile(G / ("L%02d_ct_post.f32" % L), np.float32).astype(np.float64)
        comb = np.fromfile(G / ("L%02d_ct_comb.f32" % L), np.float32).astype(np.float64).reshape(4, 4)
        rin = np.fromfile(G / ("L%02d_in.f32" % L), np.float32).reshape(4, HID).astype(np.float64)
        gold = np.fromfile(G / ("L%02d_st.f32" % L), np.float32).reshape(4, HID).astype(np.float64)
        ours = rd_bf16(RUN / ("attn%02d_streams_out.bin" % L)).reshape(4, HID).astype(np.float64)
    except FileNotFoundError:
        break
    k = int(np.argmax(post))
    base = comb[:, k] @ rin
    y_ref = (gold[k] - base) / post[k]
    y_our = (ours[k] - base) / post[k]
    r_row, r_y = rel(ours[k], gold[k]), rel(y_our, y_ref)
    # cross-check on the other usable streams
    others = [rel((ours[j] - comb[:, j] @ rin) / post[j], (gold[j] - comb[:, j] @ rin) / post[j])
              for j in range(4) if j != k and post[j] > 1e-2]
    print("  %3d %7.4f %11.3e %11.3e %11.2f%s"
          % (L, post[k], r_row, r_y, r_y / max(r_row, 1e-30),
             "   (streams %s: %s)" % ([j for j in range(4) if j != k and post[j] > 1e-2],
                                      " ".join("%.2e" % v for v in others)) if others else ""))
