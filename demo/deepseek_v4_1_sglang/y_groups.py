"""Is the 12.6x spread across L0's y column groups a local defect or a small denominator?

    python y_groups.py [run] [layer]

`y_from_row.py` recovers the attention sublayer's y from the reference's own mix and finds the chain 5.079e-3 away, with
the per-32-column relative error ranging 12.6x between the median group and the worst. Two readings are possible and
they mean opposite things: a group where y's own magnitude is tiny has a blown-up *relative* error while its absolute
error is ordinary (not a defect), or a group where y is ordinary-sized has a genuinely larger absolute error (a defect).
So each group is printed with both its magnitude and its absolute error, next to the error expected from the row's
overall level.
"""
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/e2e40_default.L3GhzV") / "dump"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 0
G = Path("/tmp/dec_ref2/layers/step1")
HID = 5120

post = np.fromfile(G / ("L%02d_ct_post.f32" % L), np.float32).astype(np.float64)
comb = np.fromfile(G / ("L%02d_ct_comb.f32" % L), np.float32).astype(np.float64).reshape(4, 4)
rin = np.fromfile(G / ("L%02d_in.f32" % L), np.float32).reshape(4, HID).astype(np.float64)


def rd_bf16(p):
    u = np.frombuffer(Path(p).read_bytes(), np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)


k = 3
base = comb[:, k] @ rin
y_ref = (np.fromfile(G / ("L%02d_st.f32" % L), np.float32).reshape(4, HID)[k] - base) / post[k]
y_our = (rd_bf16(RUN / ("attn%02d_streams_out.bin" % L)).reshape(4, HID)[k] - base) / post[k]

mag = y_ref.reshape(160, 32)
err = (y_our - y_ref).reshape(160, 32)
gmag = np.sqrt((mag ** 2).mean(1))
gerr = np.sqrt((err ** 2).mean(1))
grel = gerr / np.maximum(gmag, 1e-30)

print("L%d y: %d groups of 32 columns" % (L, 160))
print("  overall  |y| rms %.4f   |err| rms %.4e   relative %.3e"
      % (np.sqrt((y_ref ** 2).mean()), np.sqrt((err ** 2).mean()), np.linalg.norm(y_our - y_ref) / np.linalg.norm(y_ref)))
print("\n  the six worst relative-error groups, with what makes them large:")
for j in np.argsort(-grel)[:6]:
    print("    cols %4d-%4d  |y| rms %8.4f  |err| rms %9.3e  rel %9.3e   |err| vs the row's: %.2fx"
          % (32 * j, 32 * j + 31, gmag[j], gerr[j], grel[j], gerr[j] / np.sqrt((err ** 2).mean())))
print("\n  the six smallest |y| groups, for contrast:")
for j in np.argsort(gmag)[:6]:
    print("    cols %4d-%4d  |y| rms %8.4f  |err| rms %9.3e  rel %9.3e   |err| vs the row's: %.2fx"
          % (32 * j, 32 * j + 31, gmag[j], gerr[j], grel[j], gerr[j] / np.sqrt((err ** 2).mean())))

c = np.corrcoef(gmag, grel)[0, 1]
print("\n  correlation between a group's magnitude and its relative error: %+.3f" % c)
print("  (a strong negative value means the 12.6x spread is the denominator, not the arithmetic)")
