"""How much of a hop is the PUBLISH kernel? (FINDINGS 12.59.11, DSV41_E2E_HOP_PUBLISH_DIRECT's go/no-go)

AllReduceMHC's ``__call__`` is two launches -- ``_publish`` (the T x hidden bf16 contribution, sanitized and multicast
into mailbox[stage][rank]) and ``_collect`` (poll every rank's fragment, all-reduce, mHC mix, RMSNorm). The static
kernel already computes that contribution (sum_store's LOCAL_ONLY partial), so it could publish it itself and drop a
launch -- but only if the publish kernel is worth dropping: the collect launch is PDL-enabled and currently overlaps
the publish's tail, so a merged publish trades one launch for one serialized boundary.

Times the two kernels by wrapping the instance's own ``_publish`` / ``_collect`` with CUDA event pairs, so the ring
advances exactly as in a real hop (a collect without its publish would poll a generation the last collect re-armed,
and hang -- the sentinel doing its job).

    torchrun --nproc_per_node=8 bench_hop_kernels.py [--reps 200]
"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
from sgl_nvidia_mega.deepseek_v41.sm103.all_reduce_mhc import AllReduceMHC  # noqa: E402

HID, HC = 5120, 4
CKPT = "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    dev = torch.device("cuda", rank)
    cfg = json.load(open(os.path.join(CKPT, "config.json")))["text_config"]
    T = 1

    hop = AllReduceMHC(hidden_size=HID, hc_mult=HC, max_num_tokens=T,
                       top_k=int(cfg["num_experts_per_tok"]), device=dev, group=dist.group.WORLD)
    g = torch.Generator(device="cpu").manual_seed(7)
    mk = lambda *s, dt, scale=1.0: (torch.randn(*s, generator=g) * scale).to(dev).to(dt)
    x = mk(T, HID, dt=torch.bfloat16, scale=0.02).contiguous()
    R = mk(T, HC, HID, dt=torch.bfloat16, scale=0.02).contiguous()
    pre = mk(T, HC, dt=torch.float32).contiguous()
    post = mk(T, HC, dt=torch.float32).contiguous()
    comb = mk(T, HC, HC, dt=torch.float32, scale=0.3).contiguous()
    gam = (mk(HID, dt=torch.bfloat16, scale=0.01) + 1.0).contiguous()
    eps = float(cfg["rms_norm_eps"])

    # wrap the instance's two kernels: an event pair around each, recorded into `spans`
    spans = []
    pub0, col0 = hop._publish, hop._collect

    def timed(name, fn):          # (a compiled function has no __name__: pass it in)
        def inner(*args, **kwargs):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            r = fn(*args, **kwargs)
            e.record()
            spans.append((name, s, e))
            return r
        return inner

    hop._publish = timed("_publish", pub0)
    hop._collect = timed("_collect", col0)

    call = lambda: hop(x, R, post, comb, pre, gam, eps)
    for _ in range(20):        # warm (the first calls allocate the output buffers)
        call()
    torch.cuda.synchronize()
    dist.barrier()

    spans.clear()
    for _ in range(a.reps):
        call()
    torch.cuda.synchronize()

    per = {}
    for name, s, e in spans:
        per.setdefault(name, []).append(s.elapsed_time(e) * 1e3)
    ok = {k: sorted(v) for k, v in per.items()}

    if rank == 0:
        print(f"T {T}  hidden {HID}  hc {HC}  reps {a.reps}", flush=True)
        for name, v in ok.items():
            n = len(v)
            print(f"  {name:10s} median {v[n // 2]:7.2f} us  p10 {v[n // 10]:7.2f} us  "
                  f"p90 {v[9 * n // 10]:7.2f} us  n {n}", flush=True)
        if "_publish" in ok and "_collect" in ok:
            p, c = ok["_publish"][a.reps // 2], ok["_collect"][a.reps // 2]
            print(f"  hop total   {p + c:7.2f} us  (publish is {100 * p / (p + c):.0f}% of it)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
