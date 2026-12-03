# The standalone decode path: SGLang as a library, none of its serving framework

The goal is a TPOT from this branch without `launch_server`, without a scheduler,
without a tokenizer manager and without HTTP. What stays is SGLang's *library*:
the model class, the DSV4 attention backend, the KV pools, and the ops mega
replaces one at a time — which is what "op 就用原来的" asks for.

## The seam

`seam.py` is the checkpoint that decides whether the rest is possible. It builds
the real `DeepseekV4AttnBackend` and runs one decode step:

```
demo/deepseek_v4_1_mega_perf/standalone/run.sh seam.py
```

```
config: hidden=5120 heads=64 head_dim=512 ratios=[0, 0, 2, 2, ...]
pool ratios: [0, 1, 2] over 40 layers
pool: swa=8704 page=256 ratios=(1, 2)
backend built: DeepseekV4AttnBackend  trtllm=False
metadata: DSV4Metadata
forward: q (6, 8, 512) -> o (6, 8, 512) dtype torch.bfloat16
finite: True
```

No scheduler, no process group, no weights. The backend's own `__init__` reads
twelve attributes off a runner, and `shim.py` supplies exactly those at production
sizes. SGLang's attention test kit does the same thing for the same reason
(`test/kits/attention_unittest/attention_methods/dsv4_attention.py`,
`MockDSV4ModelRunner`); this is that pattern with the real model's geometry.

Four things the seam needed that are not obvious:

- `compression_ratios` is **per layer**, in layer order, not the set of distinct
  ratios. The pool derives each stage's sub-pools and the ratio-1/2
  `kv_source` mapping from the list; a sorted set fails with
  `Unsupported compression ratio: 1`.
- A decode `ForwardBatch.out_cache_loc` and `.positions` are **one entry per
  request**, not per row. The backend asserts the three per-request tensors have
  equal length.
- `backend.forward` needs a real `RadixAttention`, not an object with a
  `layer_id`: it reads `tp_q_head_num`, `v_head_dim`, `scaling`.
- `attn_sink` must be **float32**, not bf16 (FlashMLA's sparse decode checks the
  dtype), and must be present on this path.

## One rank at a time

A TP8 step nominally spans eight processes. What the harness measures is one
rank's work, which is what a lockstep step costs per rank, and what the
per-kernel benches in `third_party/sgl_nvidia_mega/benchmark/` measure too. The
collectives that would join the eight — the mHC all-reduce, the FFN post — are
not in a single-rank number and are accounted separately.
