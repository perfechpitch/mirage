# What is vendored here

| directory | what it is | edited? |
| --- | --- | --- |
| `sgl_nvidia_mega/` | NVIDIA's `sgl-nvidia-mega` checkout at `1984e1d8` (`findings(dsv41): block size 10 costs +7.7 % a step…`, 2026-11-26) | no, beyond the source checkout's own uncommitted edit, preserved in `sgl_nvidia_mega_source.patch` |
| `mega_sglang_stub/` | a `sglang` package providing only the wrappers the mega perf harness imports | ours |

Copied with `__pycache__`, `*.pyc` and `*.so` excluded; the package has no compiled
artifacts of its own (its kernels are JIT'd into `~/.cache/sglang`, and that cache is
shared with the source checkout, so the vendored copy reuses cubins rather than
recompiling them).

`sgl_nvidia_mega_source.patch` is the diff of `/opt/dlami/nvme/saboxu/sgl-nvidia-mega`
against `1984e1d8`: one file, `deepseek_v41/sm103/all_reduce_mhc.py`, holding the mHC
collapse's FP32 accumulation, the `mul.rn`/`add.rn` no-contraction path that matches the
static kernel, and the CUDA-graph-stable output buffers. The source checkout carried it
uncommitted, so a copy taken from `git archive` would not reproduce the numbers measured
here.

## Why the stub exists

The harness's benches import SGLang for two different reasons, and the stub separates
them. `flashinfer_mxfp8_quantize` and `flashinfer_bmm_fp8` are two-line forwards to
flashinfer; providing them locally removes the framework from the import graph without
touching what is measured. Everything else the benches reach for — `sglang.kernels.ops.*`,
`sglang.srt.distributed`, `sglang_srt.models` — is either a stock kernel the row is
comparing against, or framework state (a process group, a model class). Those rows load
the framework, and say so when they run.

The stub's `__getattr__` raises with the missing symbol's name, so a bench that silently
starts depending on more of SGLang announces it instead of picking it up.
