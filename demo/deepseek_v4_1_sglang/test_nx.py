"""Isolate the gate's NX path against the same arithmetic the host chain does.

The e2e run with DSV41_EG_X=1 lands at relRMS 0.19 against golden while the host chain is 0.041, so one of the two is
computing something else. This compares x_next, which the kernel writes, against a torch reference built from the R''
the same kernel just stored -- i.e. exactly what `_apply_pre_into` would do with that R'', that `pre` and that gamma.
If they agree here, the kernel is right and the difference is in how e2e binds or orders the buffers; if they do not,
the NX block itself is where to look.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import gate_demo as G

dev = torch.device("cuda")
HID, HC, T = G.HID, G.HC, G.T

w = G.gate_tensors(1, dev, nx=True)
w["norm_eps"] = 1e-20
# a gamma with a real spread, and a pre away from 0.5 so a second sigmoid would be visible
g = torch.Generator(device="cpu").manual_seed(7)
w["eg_gamma"] = (torch.randn(HID, generator=g) * 0.5 + 1.0).to(dev).to(torch.bfloat16)
w["h_pre"] = torch.rand(T, HC, generator=g).to(dev).to(torch.float32) + 0.1

flags = ["-DSTATIC_RESET_IN_KERNEL", "-DSTATIC_PDL_TRIGGER=0", "-DSTATIC_REARM", "-DSTATIC_NO_START_BARRIER"]
os.environ["DSV41_GATE_REARM"] = "1"
sk, bufs, info = G.build([w], "/tmp/nx_iso", extra_flags=flags, device=0, num_gpus=1, nx=True)

stream = torch.cuda.current_stream().cuda_stream
torch.manual_seed(3)
w["streams"].copy_(torch.randn(T, HC * HID, device=dev, dtype=torch.bfloat16))
sk.launch_stream(stream, False)
torch.cuda.synchronize()

# --- reference: _apply_pre_into's arithmetic on the R'' the kernel produced ---
R = w["streams_eg"].reshape(HC, HID)
pre = w["h_pre"][0].float()
y = (R.float() * pre[:, None]).sum(0)          # fp32 weighted sum over HC
y = y.to(torch.bfloat16).float()               # bf16 round trip
var = (y * y).mean()                           # fp32 mean over HID
rn = torch.rsqrt(var + float(w["norm_eps"]))
ref = (y * rn * w["eg_gamma"].float()).to(torch.bfloat16)

got = w["x_next"].reshape(HID)
rf, gf = ref.float(), got.float()
rel = ((rf - gf).pow(2).mean().sqrt() / rf.pow(2).mean().sqrt()).item()
cos = torch.nn.functional.cosine_similarity(rf, gf, dim=0).item()
bits = int((ref.view(torch.int16) == got.view(torch.int16)).sum())
print(f"x_next vs host arithmetic: relRMS {rel:.6f}  cos {cos:+.7f}  bits {bits}/{HID}")
print(f"  R'' norm {R.float().norm():.4f}  pre {pre.tolist()}")
print(f"  ref norm {rf.norm():.4f}  got norm {gf.norm():.4f}  ratio {(gf.norm() / rf.norm()).item():.6f}")

# is a second sigmoid in play? apply one to pre and rebuild the reference
pre2 = torch.sigmoid(pre)
y2 = (R.float() * pre2[:, None]).sum(0)
y2 = y2.to(torch.bfloat16).float()
rn2 = torch.rsqrt((y2 * y2).mean() + float(w["norm_eps"]))
ref2 = (y2 * rn2 * w["eg_gamma"].float()).to(torch.bfloat16).float()
rel2 = ((ref2 - gf).pow(2).mean().sqrt() / ref2.pow(2).mean().sqrt()).item()
print(f"  (if the kernel applied sigmoid again: relRMS {rel2:.6f})")
