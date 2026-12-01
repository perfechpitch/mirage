"""DeepSeek-V4.1's Engram gate as one static kernel (FINDINGS 12.59.4): R'' = gate(R', kv).

The gate is what the MoE kernel's static post used to do, and with the 3-generation mailbox it runs after the hop:
  streams [T, HC*HID] bf16  the hop's streams_out (this kernel's input; a LOCAL_ONLY sum_store pass makes it a node
                            output, which is what engram_gate_layer requires of its producer: a task counter)
  eg_kv   [GPUS*T, W] bf16  the attention kernel's allreduce_send output, one set (a graph tensor: ten)
  eg_qk   [HC, H] fp32      q_weight x k_weight
  h_pre   [T, HC] fp32      the next sublayer's coefficients
  eg_gamma [H] bf16         its norm weight
  x_next  [T, HID] bf16     the next sublayer's input, computed here (the gate's NX path: pre, gamma, x)
  streams_eg [T, HC*HID]    R'', which the host used to read through eg_next_x

python gate_demo.py --gpus 1 --out /tmp/gate_demo      (T from STATIC_TOKENS, default 1)
"""
import argparse
import copy
import os

import torch

HID, HC = 5120, 4
T = int(os.environ.get("STATIC_TOKENS", "1"))


def gate_tensors(gpus: int, dev, fill=None, nx: bool = False) -> dict:
    W = (HC + 1) * HID // gpus
    g = torch.Generator(device="cpu").manual_seed(12)
    mk = lambda *s, dt: (torch.randn(*s, generator=g).to(dev).to(dt))
    w = {
        "streams": torch.zeros(T, HC * HID, dtype=torch.bfloat16, device=dev),
        "eg_kv": mk(gpus * T, W, dt=torch.bfloat16),
        "eg_qk": mk(HC, HID, dt=torch.float32),
        "streams_eg": torch.zeros(T, HC * HID, dtype=torch.bfloat16, device=dev),
    }
    if nx:
        w.update({"h_pre": mk(T, HC, dt=torch.float32), "eg_gamma": mk(HID, dt=torch.bfloat16) + 1.0,
                  "x_next": torch.zeros(T, HID, dtype=torch.bfloat16, device=dev)})
    if fill is not None:
        w["streams"] = fill
    return w


def build_graph(mpk, w: dict, nx: bool = False) -> None:
    from mirage.core import bfloat16 as bf16
    t = {}

    def a(k):
        return t.setdefault(k, mpk.attach_input(torch_tensor=w[k], name=k))

    nt = lambda dims, dtype, name: mpk.new_tensor(dims=dims, dtype=dtype, name=name)
    mpk.max_bufs = 64
    # (12.59.5) external streams: the hop's so is a graph input; the gate kernel runs after the hop, so no counter wait
    nxargs = dict(pre=a("h_pre"), gamma=a("eg_gamma"), x=a("x_next"),
                  norm_eps=float(w.get("norm_eps", 1e-20))) if nx else {}
    genarg = dict(gen=a("step_gen")) if "step_gen" in w else {}
    mpk.engram_gate_layer(kv=a("eg_kv"), streams=a("streams"), weight=a("eg_qk"), output=a("streams_eg"),
                          **nxargs, **genarg)


def hand_plan(mpk, sms: int) -> dict:
    from mirage.mpk import compiler
    nodes = compiler.graph_nodes(mpk)
    names = {n.graph_idx: compiler.tname(mpk, n.outputs[0]) for n in nodes}
    grid = {"streams_eg": (HC, T, 1)}
    grids = {idx: grid[name] for idx, name in names.items()}
    lists, k = [[] for _ in range(sms)], 0
    for name in ("streams_eg",):
        for idx, nm in names.items():
            if nm != name:
                continue
            for x in range(grids[idx][0]):
                for y in range(grids[idx][1]):
                    lists[k % sms].append((idx, (x, y, 0)))
                    k += 1
    return {"grids": grids, "lists": [copy.deepcopy(lists) for _ in range(mpk.num_gpus)]}


def build(ws: list, out: str, extra_flags: list = None, device: int = 0, num_gpus: int = None, rank: int = None,
          exchange_pool=None, nx: bool = False):
    from mirage.mpk import compiler
    from mirage.mpk.static_megakernel import StaticMegakernel
    gpus = num_gpus or len(ws)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    mpk = StaticMegakernel(num_gpus=gpus, num_sms=sms)
    build_graph(mpk, ws[0], nx=nx)
    p = hand_plan(mpk, sms)
    paths, info = compiler.compile_plan(mpk, p, os.path.join(out, "schedules"))
    nodes = compiler.graph_nodes(mpk)
    print("PATHS", paths, flush=True)
    print("GRIDS", info.get("grids"), flush=True)
    bufs = [{compiler.tname(mpk, n.outputs[0]): torch.zeros(n.info["out_buffer"](n)[0], dtype=torch.uint8, device=wg["streams_eg"].device)
             for n in nodes if n.info["out_buffer"] is not None and not n.info["exchange"]} for wg in ws]
    # scalars in a weight dict (e.g. norm_eps, already lowered to params via float_bits) are not buffers: drop them
    sk = mpk.compile_static(paths, gpu_tensors=[{k: v for k, v in {**wg, **bg}.items() if isinstance(v, torch.Tensor)}
                                                for wg, bg in zip(ws, bufs)], out_dir=os.path.join(out, "build"),
                            extra_flags=extra_flags, device=device,
                            **({} if rank is None else {"rank": rank, "exchange": exchange_pool.take(mpk.exchange_region_bytes())}))
    for wg in ws:
        torch.cuda.synchronize(wg["streams_eg"].device)
    return sk, bufs, dict(info, paths=paths, mpk=mpk, plan=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--out", default="/tmp/gate_demo")
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device("cuda")
    w = gate_tensors(a.gpus, dev)
    flags = ["-DSTATIC_RESET_IN_KERNEL", "-DSTATIC_PDL_TRIGGER=0"]
    if os.environ.get("DSV41_GATE_REARM", "0") != "0":   # 12.59.6: with REARM the single-set kv is wiped by a
        flags.append("-DSTATIC_REARM")                   # late reader on another rank (the deadlock); the 3-generation
                                                         # protocol is the fix, this flag is for the NX path only
    sk, bufs, info = build([w], a.out, extra_flags=flags, device=0, num_gpus=a.gpus,
                           rank=0 if a.gpus > 1 else None)
    print("grids", info["grids"])
    stream = torch.cuda.current_stream().cuda_stream
    for i in range(a.reps):
        if i == 0:
            w["streams"].copy_(torch.randn(T, HC * HID, device=dev, dtype=torch.bfloat16))
        sk.launch_stream(stream, False)
    torch.cuda.synchronize()
    out = w["streams_eg"].float()
    print(f"streams_eg norm {out.norm().item():.4f} finite {bool(torch.isfinite(out).all())} "
          f"changed {(out != 0).any().item()} x_next norm {w['x_next'].float().norm().item():.4f}")


if __name__ == "__main__":
    main()
