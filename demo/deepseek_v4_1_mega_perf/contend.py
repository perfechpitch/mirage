#!/usr/bin/env python3
"""How contended is each GPU right now: achieved HBM read bandwidth, per device.

A cold 4 GiB read is the cheapest honest probe of whether a microsecond measured here
means anything. On an idle node it reads ~8 TB/s; a training job on the same device
takes most of it, and the mega MoE rows are exactly the ones that feel it, because they
stream 192 experts' weights per half.

    demo/deepseek_v4_1_mega_perf/contend.py            # every visible device
    demo/deepseek_v4_1_mega_perf/contend.py --devices 5 7 --gib 2 --rounds 5
"""

from __future__ import annotations

import argparse
import statistics
import sys

import torch

IDLE_TBPS = 8.0  # B300 SXM6 peak, the number a quiet device should approach


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, nargs="+")
    p.add_argument("--gib", type=int, default=4)
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()

    visible = (
        a.devices
        if a.devices is not None
        else list(range(torch.cuda.device_count()))
    )
    print(f"# cold {a.gib} GiB read, {a.rounds} rounds, idle reference {IDLE_TBPS} TB/s")
    print("# device  median    min      max      of idle")
    best: tuple[float, int] | None = None
    for d in visible:
        # Events are bound to the current device, so everything for one probe happens
        # inside that device's context; otherwise elapsed_time pairs a device-0 event
        # with a device-d kernel and the read comes out in the hundreds of TB/s.
        with torch.cuda.device(d):
            name = torch.cuda.get_device_name(d)
            big = torch.empty(a.gib << 30, dtype=torch.uint8, device=d).view(
                torch.float32
            )
            big.normal_()
            torch.cuda.synchronize(d)
            times = []
            for _ in range(a.rounds):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                big.sum()
                end.record()
                torch.cuda.synchronize(d)
                times.append(start.elapsed_time(end))
            nbytes = big.numel() * 4
            del big
            torch.cuda.empty_cache()
        tbps = sorted(nbytes / t / 1e9 for t in times)
        med, lo, hi = statistics.median(tbps), tbps[0], tbps[-1]
        print(
            f"  {d}      {med:6.2f}  {lo:6.2f}  {hi:6.2f}   {100 * med / IDLE_TBPS:5.1f} %"
            f"   {name}"
        )
        if best is None or med > best[0]:
            best = (med, d)
    if best is not None:
        print(f"# freest: device {best[1]} at {best[0]:.2f} TB/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
