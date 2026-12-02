import json
import statistics

d = json.load(open("/opt/dlami/nvme/saboxu/runs/opt_b70_tt40/task_times.json"))
lays = [k for k in d if k.startswith("fused")]

print("%-8s %8s %8s %8s %8s %7s" % ("layer", "crit_us", "mean_us", "max_us", "headroom", "busy%"))
crit_sum = mean_sum = 0.0
head = []
for lay in lays:
    rows = d[lay]["rows"]
    busy = []
    crit = 0.0
    for r in rows:
        ts = r["tasks"]
        if not ts:
            busy.append(0.0)
            continue
        b = sum(t["busy"] for t in ts) / 1000.0
        busy.append(b)
        span = (max(t["end"] for t in ts) - min(t["start"] for t in ts)) / 1000.0
        crit = max(crit, span)
    m = sum(busy) / len(busy)
    mx = max(busy)
    crit_sum += crit
    mean_sum += m
    head.append(mx - m)
    print("%-8s %8.1f %8.1f %8.1f %8.1f %6.1f%%"
          % (lay, crit, m, mx, mx - m, 100 * m / crit if crit else 0))

n = len(lays)
print("\nmean critical path      %.1f us/layer -> %.0f us over 40" % (crit_sum / n, crit_sum / n * 40))
print("mean SM-mean busy       %.1f us/layer -> %.0f us over 40   (the balance floor)" % (mean_sum / n, mean_sum / n * 40))
print("mean balancing headroom %.1f us/layer -> %.0f us over 40" % (sum(head) / n, sum(head) / n * 40))
print("\nmeasured step (this capture): 3713.9 us -> %.1f us/layer" % (3713.9 / 40))
print("outside the kernels:          %.1f us/layer" % (3713.9 / 40 - crit_sum / n))
