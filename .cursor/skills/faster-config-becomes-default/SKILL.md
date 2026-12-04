---
name: faster-config-becomes-default
description: >-
  Promote a measured decode configuration to the project baseline the moment it beats the current
  one, and write down the ones that lose. Use after any end-to-end DeepSeek-V4.1 run in
  demo/deepseek_v4_1_sglang, when a flag arm, kernel change or plan change produced a step time,
  when comparing two runs against the recorded baseline, or when asked "what is the baseline now"
  or "put this in findings".
---

# A faster configuration becomes the default immediately

Every measured end-to-end run in this repository produces one number: the median step of the
40-layer decode. The current baseline is that number for the shipped default flags. A run that is
faster replaces it in the same turn, without waiting to be asked. A run that is slower is recorded
with its number so the lever is not pulled again.

## The three actions, in one turn

1. **Promote the flag.** Set the winning value as the default in
   `demo/deepseek_v4_1_sglang/run_e2e40.sh` (or `e2e_decode.py` when the value is derived there),
   keeping the previous setting reachable through an explicit override. Never leave a measured
   winner behind an opt-in flag: the next person runs the defaults.
2. **Record both arms.** Append a section to `demo/deepseek_v4_1_sglang/FINDINGS_correctness.md`
   with median and min for the new arm and for the baseline it beat, the run directory, the exit
   code, and what the numerics did (see below).
3. **State the new baseline** in the reply, so the next comparison has a number to beat.

Then commit and push to `upstream/ds41_mega`. `origin` (mirage-project/mirage.git) rejects this
account.

## What counts as a result

A promotion needs a measured median step from a completed run, compared against a baseline that
was measured the same way. Report min and p90 alongside it, because a single median inside the
run-to-run spread is not a difference.

| Evidence | Verdict |
|---|---|
| two runs, same shape, medians 100 us apart, mins ordered the same way | promote |
| one run whose median lands inside the other's p10-p90 | say so; do not promote on this pair |
| a kernel microbenchmark alone | not a step time; do not promote |
| a profile build (`run_tt_tmp.sh`, nsys) that inflates the step | use it for attribution, not promotion |

Two runs must not share the GPUs. A second job on the same eight GPUs makes both numbers
unusable; check for a live `torchrun` before starting, and say in FINDINGS when one was sharing.

## Numerics travel with the number

A faster arm is only a baseline if its output is still acceptable. Record, every time:

- `cmp_logits_final.py` on the run's `dump/logits.bin`: relative RMS, scale, and the top-1 pair.
  The reference points are 0.03926 for the cluster-8 FlashMLA path and 0.03972 for the pre-FlashMLA
  two-launch baseline, both with top-1 343/343.
- whether the replay fingerprints are stable across all timed steps
- whether all layer `x_out` and the logits are finite

An arm that moves logits measurably (relative RMS from 0.0393 to 0.0408 counts) is still eligible,
but the shift is part of the record, not a footnote. State which layer the dumps first differ at.

## Negative results are also the deliverable

Write the slower arm down with its number. A dead lever that is in FINDINGS is not re-tried; one
that exists only in chat comes back next session. Two examples already in the record: the expert
queue split finer (`STATIC_SWIGLU_FINE=1`) costs 162 us, and `IT_CTAS=8` on `indexer_topk` buys
nothing because the task was never on the chain.

## Reporting shape

```
new default: <flag=value>   3965.9 us median / 3936.8 min
previous:    <flag=value>   4070.9 us median / 4029.2 min
numerics:    logits relRMS 0.04075 (was 0.03926), top-1 343/343, 5/5 replays identical
next lever:  <the thing the profile says is biggest>
```
