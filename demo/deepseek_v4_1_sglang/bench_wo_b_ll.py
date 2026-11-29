#!/usr/bin/env python
"""B21: FlashInfer mxfp8_ll vs mirage critical-path wo_b shape on B300."""
from __future__ import annotations
import sys
import torch
sys.path.insert(0, "/opt/dlami/nvme/saboxu/sgl-nvidia-mega")
from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll

def bench_graph(fn, warmup=20, reps=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    starter, ender = torch.cuda.Event(True), torch.cuda.Event(True)
    times = []
    for _ in range(reps):
        starter.record()
        g.replay()
        ender.record()
        ender.synchronize()
        times.append(starter.elapsed_time(ender) * 1000.0)
    times.sort()
    return times[len(times)//2], times[len(times)//10], times[(9*len(times))//10]

def main():
    torch.cuda.set_device(0)
    assert mxfp8_ll.supported()
    print("device", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0))
    shapes = [
        ("wo_b_tp8_full", 1, 5120, 1024),
        ("wo_b_tp8_one_kpart", 1, 5120, 512),
        ("one_mirage_tile", 1, 128, 512),
        ("wo_b_tp4_full", 1, 5120, 2048),
    ]
    for name, m, n, k in shapes:
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        a_q, a_s = mxfp8_ll.quantize(a)
        w_q, w_s = mxfp8_ll.quantize(w)
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        def run(a_q=a_q, a_s=a_s, w_q=w_q, w_s=w_s, out=out):
            mxfp8_ll.linear(a_q, a_s, w_q, w_s, out=out)
        med, p10, p90 = bench_graph(run)
        ref = (a.float() @ w.float().T).bfloat16()
        run()
        torch.cuda.synchronize()
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        print(f"{name:24s} MNK=({m},{n},{k})  graph_us med={med:.2f} p10={p10:.2f} p90={p90:.2f}  relRMS_vs_bf16={rel:.3e}")
    print()
    print("COMPARE: mirage critical SM wo_b fused tile ~65-68 us (one of 80 tiles).")
    print("         mxfp8_ll full wo_b_tp8 = med above (entire N=5120,K=1024).")

if __name__ == "__main__":
    main()
