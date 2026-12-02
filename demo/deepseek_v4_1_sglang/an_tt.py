import json
import collections
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/saboxu/runs/opt_b70_tt40/task_times.json"
d = json.load(open(p))

nodes = [k for k in d if k.startswith("fused")]
print("layers:", len(nodes))

# per node: total busy across all SMs, and how many tasks
tot = collections.Counter()
cnt = collections.Counter()
for lay in nodes:
    for row in d[lay]["rows"]:
        for t in row["tasks"]:
            tot[t["node"]] += t["busy"]
            cnt[t["node"]] += 1

nl = len(nodes)
print("\n=== per-node busy, averaged over %d layers (us) ===" % nl)
print("%-28s %9s %8s %7s %6s" % ("node", "sum_us", "tasks", "per_task", "share"))
grand = sum(tot.values()) / nl
for n, v in tot.most_common(14):
    print("%-28s %9.2f %8.0f %7.2f %5.1f%%"
          % (n, v / nl / 1000, cnt[n] / nl, v / cnt[n] / 1000, 100.0 * v / sum(tot.values())))

# critical path: the SM whose first start .. last end is longest
print("\n=== critical path per layer (us) ===")
print("%-8s %10s %10s %8s" % ("layer", "path_us", "crit_sm", "tasks"))
paths = []
for lay in nodes:
    best = None
    for row in d[lay]["rows"]:
        ts = row["tasks"]
        if not ts:
            continue
        span = (max(t["end"] for t in ts) - min(t["start"] for t in ts)) / 1000.0
        if best is None or span > best[0]:
            best = (span, row["sm"], len(ts))
    paths.append(best)
    print("%-8s %10.1f %10d %8d" % (lay, best[0], best[1], best[2]))

avg_path = sum(x[0] for x in paths) / len(paths)
print("mean critical path: %.1f us  (min %.1f max %.1f)" % (avg_path, min(x[0] for x in paths), max(x[0] for x in paths)))

# the critical SM's own task list, for the slowest layer
slow = max(range(len(nodes)), key=lambda i: paths[i][0])
lay = nodes[slow]
target_sm = paths[slow][1]
print("\n=== slowest layer %s, critical SM %d: its task list ===" % (lay, target_sm))
for row in d[lay]["rows"]:
    if row["sm"] != target_sm:
        continue
    ts = row["tasks"]
    base = min(t["start"] for t in ts)
    prev = base
    print("%-28s %8.1f %8.1f %7.1f" % ("node", (t["start"] - base) / 1000.0, t["busy"] / 1000.0, (t["start"] - prev) / 1000.0))
    prev = t["start"]
    for t in ts:
        print("%-28s %8.1f %8.1f %7.1f" % (t["node"], (t["start"] - base) / 1000.0, t["busy"] / 1000.0, (t["start"] - prev) / 1000.0))
        prev = t["start"]
    break

# idle: how much of each SM's span is not busy
print("\n=== occupancy of the critical path (slowest layer) ===")
row = [r for r in d[lay]["rows"] if r["sm"] == target_sm][0]
ts = row["tasks"]
span = (max(t["end"] for t in ts) - min(t["start"] for t in ts)) / 1000.0
busy = sum(t["busy"] for t in ts) / 1000.0
print("span %.1f us, busy %.1f us -> %.1f%% busy, %.1f us idle/waiting" % (span, busy, 100 * busy / span, span - busy))
