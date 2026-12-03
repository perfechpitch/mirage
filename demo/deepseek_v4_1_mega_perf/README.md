# DeepSeek-V4.1-Flash, bs1: the mega perf harness, run from this branch

`third_party/sgl_nvidia_mega` is a vendored copy of the NVIDIA `sgl-nvidia-mega`
checkout (commit `1984e1d8`, plus that checkout's one local edit to
`deepseek_v41/sm103/all_reduce_mhc.py`). Its `benchmark/` directory is the harness every
number in `docs/findings/deepseek_v41_bs1_attention.md` came from, and it is what this
branch measures against. Nothing under `third_party/sgl_nvidia_mega` is edited: the
harness runs as published, so a number here and a number there are the same measurement.

Three things were added on top, all outside the vendored tree:

- `third_party/mega_sglang_stub/` — a `sglang` package providing only the wrappers the
  harness imports (`flashinfer_mxfp8_quantize`, `flashinfer_bmm_fp8`, each a forward to
  flashinfer, argument-for-argument SGLang's own). Anything else raises, so a new
  framework dependency shows up as a named missing symbol rather than a silent one.
- `demo/deepseek_v4_1_mega_perf/` — the entry point, the shape table, and the suite.
- `runs/mega_perf/` — the suite's logs.

## The topology: attention TP8, MoE TP4 x EP2, bs1

`benchmark/ab_serve.sh`'s `AB_TOPO=tp8` arm, the published two-tray number: attention
tensor-parallel 8, the routed-expert GEMMs TP4 inside a tray with EP2 across the two
trays, one request with DSpark block 5, so **6 verify rows**.

How that lands on each bench:

| bench | TP4 (other column) | TP8 x EP2 (default here) | why |
| --- | --- | --- | --- |
| `routed_moe` | `--local-experts 384` | `--local-experts 192 --offset 0` | one EP2 rank's expert window |
| `moe_chain` | `--shared-n 576` | `--local-experts 192 --shared-n 288` | shared shard is 2304/tp |
| `shared_fold` | `--inter 576` | `--inter 288` | same, standalone |
| `attn_half`, `index_chain` | `--heads 16` | `--heads 8` | 64 heads over tp |
| `lm_head` | `--n 32320` | `--n 16160` | 129280 over world |
| `markov`, `draft_tail` | `--world 4` | `--world 8` | these shard vocab over the world |
| `core_lean` | `--extra-tokens 2048` | `--extra-tokens 1024` | 8K context sharded over tp |

`shapes.py` prints the whole table straight from the checkpoint's `config.json`, so a
width on a command line traces to the model rather than to a previous run's default:

```
demo/deepseek_v4_1_mega_perf/shapes.py
```

## Which rows load SGLang, and why

`run_bench.sh` puts the stub first on `PYTHONPATH` and the vendored tree second, asserts
that the `sglang` that resolved is the stub and that `sgl_nvidia_mega` resolved to the
vendored copy, and only then runs the bench. SGLang is installed in that interpreter
(flashinfer arrives with it) and is never imported.

Six rows hold that line:

| row | what it measures |
| --- | --- |
| `routed_moe` | route + GEMM1 + GEMM2, the routed pair alone |
| `moe_chain` | router + top-k + route + the routed pair, fixed routing, `--side 0` |
| `attn_half` | one layer's attention half, 8 heads/rank, window plus 512 compressed |
| `q_cluster` | the attention query cluster kernel and its neighbours |
| `core_lean` | swap-AB partial + combine, and muLLM's one-launch core |
| `lm_head` | the LM-head shard, N 16160 |

The other eight cannot, and not by preference. Their printed number is a **delta against
SGLang's stock kernel for the same op**, so SGLang has to be present for the row to mean
anything: `tp8_attn`'s `wo_a_g1_sglang` arm, `index_chain`'s and `reindex_select`'s
`--stock` arms, `shared_fold`'s router GEMM (`tiny_gemm_bf16`), `moe_chain_side`'s
shared-expert activation (`silu_and_mul_clamp`). Or the row is a distributed one and
initialises `parallel_state` (`boundary_levers`, `markov`, `draft_tail`). Those run with
`MEGA_PERF_ALLOW_FRAMEWORK=1`; the row prints `(FRAMEWORK, comparison arm only)` so a
framework number is never mistaken for a mega number.

A bench that needs a symbol the stub does not have fails with the symbol's name, which is
how the line above was drawn rather than guessed.

## Running

One bench:

```
CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/run_bench.sh \
    bench_deepseek_v41_routed_moe.py --local-experts 192 --offset 0 --distinct 32
```

The whole suite at TP8 x EP2, or named rows:

```
CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/suite_bs1.sh
CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/suite_bs1.sh routed_moe moe_chain lm_head
CUDA_VISIBLE_DEVICES=7 demo/deepseek_v4_1_mega_perf/suite_bs1.sh --topo tp4 routed_moe
```

`MEGA_PERF_PYTHON` overrides the interpreter (default: the venv carrying flashinfer).
The kernel cache stays at `~/.cache/sglang`, so the benches reuse the cubins the
published runs compiled. `run_bench.sh` also puts that interpreter's `bin` and
`/usr/local/cuda/bin` on `PATH`, because flashinfer's fp4 JIT shells out to `ninja` and
`ninja` lives in the venv, which is not activated when the interpreter is called by path.

## The protocol the numbers obey

Copied from `benchmark/README.md` and `ab_step_times.py`, because a number without it is
not comparable to the published one:

- One node, both arms interleaved, never side by side in time.
- Palindromic order (A B B A) within a repeat, so drift lands on both arms.
- Report medians over repeats; a difference inside the run-to-run band is not a result.
- Fixed routing (`--distinct` / `--pool`) when the arm is not about routing, so both arms
  run the same expert GEMMs.
- Cold weights for anything bandwidth bound: more bytes than L2 holds.

## What the model contributes, and what it does not

The checkpoint is the shape source, not a weight source. Every bench in
`benchmark/bench_deepseek_v41_*.py` allocates its own tensors from a seeded generator;
none reads a `safetensors` file. That is why they finish in seconds, and why they measure
kernels rather than a model. The measured quantity is a kernel's microseconds at this
model's geometry.

## The contamination on this node

These GPUs are shared and the lease is at 100 % utilisation from other work, so a
microsecond read here is not a microsecond read on an idle node. What the harness gives
on this node is that every row builds, is shaped right, and produces a paired comparison
on identical load. Absolute microseconds come later, on a quiet node, from the same
commands.
