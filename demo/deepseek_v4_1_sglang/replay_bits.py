"""Replay: two runs of the same script must agree bit for bit where the code is deterministic.

    python replay_bits.py runA runB

The post-graph live chain is what has to repeat: `logits.bin`, every `*_x_out` and every `*_streams_out` -- the tensors
the step's arithmetic produces. The per-rank partial buffers (`*_part`, `*_buf_*`) are aliased scratch that a later task
in the same layer overwrites, so two runs of identical code legitimately differ there; they are counted separately so
the report cannot be read as a failure when it is not one.
"""
import hashlib
import sys
from pathlib import Path

A = Path(sys.argv[1]) / "dump"
B = Path(sys.argv[2]) / "dump"


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def cls(n):
    return "row" if ("x_out" in n or "streams_out" in n or n == "logits.bin") else "scratch"


rows = same = diff_rows = 0
scratch_same = scratch_diff = 0
bad = []
for p in sorted(A.glob("*.bin")):
    q = B / p.name
    if not q.exists():
        continue
    ok = md5(p) == md5(q)
    if cls(p.name) == "row":
        rows += 1
        same += ok
        if not ok:
            diff_rows += 1
            bad.append(p.name)
    else:
        scratch_same += ok
        scratch_diff += not ok

print("rows (logits, x_out, streams_out): %d files, %d identical, %d differ" % (rows, same, diff_rows))
print("scratch (aliased per-rank partials): %d files, %d identical, %d differ" % (
    scratch_same + scratch_diff, scratch_same, scratch_diff))
if bad:
    print("  rows that differ: " + ", ".join(bad[:12]) + (" ..." if len(bad) > 12 else ""))
