"""Per-node spans from --task-times dumps.

Each capture entry ("attn0", "moe0", ...) holds, per SM, the tasks that CTA ran with
absolute ns timestamps. The node span is the first start to the last end, and the
step is the union of the 80 spans.
"""
import json
import sys


def spans(path):
    d = json.load(open(path))
    out = []
    for key, ent in d.items():
        lo = hi = None
        for row in ent["rows"]:
            for t in row["tasks"]:
                st, en = t["start"], t["end"]
                lo = st if lo is None else min(lo, st)
                hi = en if hi is None else max(hi, en)
        if lo is not None:
            out.append((key, lo, hi))
    return out


def main(path):
    s = spans(path)
    s.sort(key=lambda x: x[1])
    base = min(x[1] for x in s)
    step = max(x[2] for x in s) - base
    print(f"{len(s)} nodes, span {step / 1e3:.1f} us")
    attn = moe = 0.0
    for key, lo, hi in s:
        dur = (hi - lo) / 1e3
        if key.startswith("attn"):
            attn += dur
        else:
            moe += dur
    print(f"attention total {attn:.1f} us, moe total {moe:.1f} us")
    order = {"attn": 0, "moe": 1}
    i = 0
    print(f"{'node':>10} {'start':>9} {'dur':>8} {'gap':>7}")
    prev_end = None
    for key, lo, hi in s:
        start = (lo - base) / 1e3
        dur = (hi - lo) / 1e3
        gap = "" if prev_end is None else f"{(lo - prev_end) / 1e3:.2f}"
        print(f"{key:>10} {start:9.2f} {dur:8.2f} {gap:>7}")
        prev_end = hi if prev_end is None else max(prev_end, hi)
        i += 1


if __name__ == "__main__":
    main(sys.argv[1])
