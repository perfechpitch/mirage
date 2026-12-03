# The standalone decode path: SGLang as a library, none of its serving framework

The goal is a TPOT from this branch without `launch_server`, without a scheduler,
without a tokenizer manager and without HTTP. What stays is SGLang's *library*:
the model class, the DSV4 attention backend, the KV pools, and the ops mega
replaces one at a time — which is what "op 就用原来的" asks for.

## Speculative decoding is the step, not an add-on

A covered step is a DSpark **verify** step: `dspark_block_size` (5) draft tokens
plus one, so the width mega covers at batch 1 is **6 rows**. The loop that
produces those rows lives in `DSparkWorkerV2.forward_batch_generation(batch)` —
draft block, target verify, acceptance — and it is what a step costs. A driver
that skipped it would measure a decode step this model never runs.

```
torchrun --nproc_per_node=8 driver.py --tp 8 --ep 2 --ctx 8192
```

Two numbers, and they are different:

- `step_ms` — one speculative step: draft + verify + accept.
- `tpot_ms` — `step_ms / accepted`. This is the one to compare against a decode
  TPOT, and it depends on how many drafted tokens survive. With dummy weights the
  proposals are noise, so `step_ms` is the honest reading there.

## The seam (proven)

`seam.py` builds the real `DeepseekV4AttnBackend` and runs one decode step:

```
demo/deepseek_v4_1_mega_perf/standalone/run.sh seam.py
```
```
pool: swa=8704 page=256 ratios=(1, 2)
backend built: DeepseekV4AttnBackend  trtllm=False
metadata: DSV4Metadata
forward: q (6, 8, 512) -> o (6, 8, 512) dtype torch.bfloat16
finite: True
```

No scheduler, no process group, no weights. The backend's `__init__` reads twelve
attributes off a runner, and `shim.py` supplies exactly those at production
sizes — the pattern SGLang's own attention test kit uses
(`MockDSV4ModelRunner`), applied at this model's geometry.

Four things the seam needed that are not obvious:

- `compression_ratios` is **per layer**, in layer order, not the set of distinct
  ratios. The pool derives its sub-pools and the ratio-1/2 `kv_source` mapping
  from the list; a sorted set dies on `Unsupported compression ratio: 1`.
- A decode `ForwardBatch.out_cache_loc` and `.positions` are **one entry per
  request**, not per row.
- `backend.forward` reads `tp_q_head_num`, `v_head_dim` and `scaling` off a real
  `RadixAttention`.
- `attn_sink` is **float32** on this path and must be present.

## The driver (in progress)

What the no-server path had to supply, each found by running it:

| thing | why |
|---|---|
| `publish(server_args, role="scheduler", ranks=SpawnRanks(...))` | every rank read, `tp_rank` first, has nothing to answer with otherwise |
| `tokenizer_path=CKPT` | the Engram hasher n-grams come from the tokenizer, so the model cannot be built without one |
| `random_seed=0` | the launcher seeds each worker |
| `page_size=256`, `chunked_prefill_size=-1`, `cuda_graph_config` | override-built configs do not run the resolve step that would default these |
| `speculative_num_draft_tokens = block + 1` | same: DSPARK's resolve hook derives it from the block size |
| `attention_backend="dsv4"` | `flashmla` builds the MLA backend, which reads config fields this model lacks |

Status: the model builds, the KV pools allocate, and decode-graph capture starts.
It stops inside the target's warm-up, in the MoE: the routed experts resolve to
the **Triton** runner while the checkpoint packs them as FP4
(`quantization_config.expert_dtype: fp4`), so the runner reads packed bytes as
BF16 and fails a hidden-size assertion. `SGLANG_DSV4_FP4_EXPERTS=1` and an
explicit `moe_runner_backend=flashinfer_trtllm` both leave it on the Triton
path — that is the next thing to chase, and it is a config-plane question, not a
mega one: the step functions are written against the FlashInfer TRT-LLM method.

## One rank at a time

A TP8 step spans eight processes. The width has to be real: SGLang's group
builder asserts `world_size == tp_size * pp_size`, so one process cannot declare
itself a rank of a TP8 group and still shape its weights for TP8. That constraint
is the right one to inherit — the measured step runs the real collectives.
