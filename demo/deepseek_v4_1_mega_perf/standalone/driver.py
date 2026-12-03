#!/usr/bin/env python3
"""A decode step at a time: SGLang as a library, its serving framework absent.

``TpModelWorker`` is where the speculative loop lives: it owns the model runner,
and ``DSparkWorkerV2.forward_batch_generation(batch)`` runs one whole covered
step — the draft's block of proposals, the target's verify of
``dspark_block_size + 1`` rows, and the acceptance that turns them into tokens.
Driving that method is driving the thing the slow path of a serving step costs,
without ``launch_server``, a scheduler, a detokenizer or HTTP.

    torchrun --nproc_per_node=8 driver.py --tp 8 --ep 2 --ctx 8192

The width has to be real: SGLang's group builder asserts
``world_size == tp_size * pp_size``, so one process cannot declare itself a rank
of a TP8 group and still shape its weights for TP8. That constraint is the right
one to inherit — the step this measures runs the real collectives.

Two numbers, and they are different:

- ``step_ms`` — one speculative step: draft + verify + accept.
- ``tpot_ms`` — ``step_ms / accepted``: time per token actually produced. This is
  the number to compare against a decode TPOT, and it depends on how many of the
  ``block + 1`` drafted tokens survive. With ``--load-format dummy`` the draft's
  proposals are noise, so ``accepted`` is meaningless and ``tpot_ms`` with it —
  read ``step_ms`` there, and use real weights for the accept length.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

CKPT = os.environ.get(
    "MEGA_PERF_CKPT", "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--ep", type=int, default=2)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--block", type=int, default=5, help="DSpark draft block size")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--load-format", default="dummy")
    p.add_argument("--mem-fraction", type=float, default=0.80)
    p.add_argument("--no-spec", action="store_true", help="run without DSPARK")
    p.add_argument("--json", default="")
    return p.parse_args()


def main() -> int:
    a = parse()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != a.tp:
        raise SystemExit(f"world_size {world} != --tp {a.tp}: run under torchrun")

    # The checkpoint packs its routed experts as FP4 (config.json's
    # quantization_config.expert_dtype) but declares no
    # routed_experts_quant_method, so SGLang only takes the FP4 layout when told.
    # Without this the Triton MoE runner reads packed FP4 bytes as BF16 and dies
    # on a hidden-size assertion.
    os.environ.setdefault("SGLANG_DSV4_FP4_EXPERTS", "1")

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.runtime_context import SpawnRanks, get_context, publish
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # The config holds the device *type*; the index is the launcher's placement,
    # which is what the rank bundle carries.
    torch.cuda.set_device(local_rank)
    device = "cuda"

    spec_fields = {}
    if not a.no_spec:
        # DSPARK's block size is gamma; the verify window is gamma + 1. This is
        # the width mega covers, and the width the batch is built at.
        spec_fields = {
            "speculative_algorithm": "DSPARK",
            "speculative_dspark_block_size": a.block,
            # The server args' resolve step derives these from the block size;
            # an override-built config does not run that step.
            "speculative_num_draft_tokens": a.block + 1,
            "speculative_num_steps": 1,
        }
    # The draft of a DSpark checkpoint is the MTP head in the same checkpoint.
    server_args = get_context().override_server_args(
        model_path=CKPT,
        # The Engram hasher n-grams come from the tokenizer, so the model needs
        # one; server_args.resolve_once would have defaulted this from the model
        # path, and an override-built config does not run that.
        tokenizer_path=CKPT,
        tp_size=a.tp,
        ep_size=a.ep,
        device=device,
        attention_backend="dsv4",
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        load_format=a.load_format,
        mem_fraction_static=a.mem_fraction,
        # No chunked prefill: there is no prefill here, and the deep-GEMM
        # config builder compares this against 1.
        chunked_prefill_size=-1,
        # The pool and the backend both assert this.
        page_size=256,
        # The checkpoint's routed experts are FP4; the MoE runner that reads
        # that layout is the FlashInfer TRT-LLM one, which is also what mega's
        # step functions are written against.
        moe_runner_backend="flashinfer_trtllm",
        # The step is designed to run inside a captured decode graph; prefill
        # graphs are what an offline decode measurement does not have.
        cuda_graph_config=CudaGraphConfig(
            # One graph per verify width. bs is the batch of requests; the
            # rows a step runs is that times the width, so one request at the
            # DSpark width is the graph this step replays.
            decode=PhaseConfig(backend=Backend.FULL, bs=[1]),
            prefill=PhaseConfig(backend=Backend.DISABLED),
        ),
        **spec_fields,
    ).install()

    torch.distributed.init_process_group(
        "nccl",
        rank=rank,
        world_size=world,
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    # The launcher's job, and it comes before the groups: the widths the group
    # builder reads are projected from the published config, and this process's
    # ranks from the bundle. Without it the first rank read has nothing to
    # answer with.
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=rank, gpu_id=local_rank),
    )
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=local_rank, backend="nccl"
    )
    initialize_model_parallel()
    torch.distributed.barrier()

    nccl_port = int(os.environ.get("MASTER_PORT", "29500"))
    t0 = time.perf_counter()
    # The launcher seeds each worker; a worker built directly has to be told.
    target = TpModelWorker(server_args, local_rank, nccl_port, random_seed=0)
    target.alloc_memory_pool()
    target.init_attention_backends()

    spec = None
    alg = SpeculativeAlgorithm.from_string(server_args.speculative_algorithm)
    if not alg.is_none():
        spec = alg.create_worker(server_args)(server_args, local_rank, nccl_port, target)
        spec.alloc_memory_pool()
        spec.init_attention_backends()
        spec.init_cuda_graphs()
    target.init_cuda_graphs()
    torch.cuda.synchronize()
    torch.distributed.barrier()
    if rank == 0:
        print(
            f"[r0] ready in {time.perf_counter() - t0:.0f}s"
            f"  spec={server_args.speculative_algorithm}"
            f"  kv tokens={target.model_runner.max_total_num_tokens}",
            flush=True,
        )

    driver = spec if spec is not None else target
    batch, rows = build_batch(driver, a)
    if rank == 0:
        print(
            f"[r0] batch: ctx={a.ctx} verify rows={rows}"
            f"  out_cache_loc={tuple(batch.out_cache_loc.shape)}",
            flush=True,
        )

    warm = [run_step(driver, batch) for _ in range(a.warmup)]
    torch.cuda.synchronize()
    torch.distributed.barrier()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(a.steps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(a.steps)]
    accepted = []
    for i in range(a.steps):
        starts[i].record()
        accepted.append(run_step(driver, batch))
        ends[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]

    if rank == 0:
        report(times, accepted, a, rows)
    torch.distributed.barrier()
    return 0


def build_batch(driver, a):
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in __import__("sys").path:
        __import__("sys").path.insert(0, sys_path)
    from batch import build_decode_batch

    worker = getattr(driver, "target_worker", driver)
    return build_decode_batch(worker=worker, ctx=a.ctx)


def run_step(driver, batch) -> int:
    """One step; returns how many tokens it produced."""
    out = driver.forward_batch_generation(batch)
    lens = getattr(out, "accept_length_per_req_cpu", None)
    if not lens:
        return 1
    # The verify step's rows are the drafts; the accepted count is the tokens.
    n = int(sum(lens))
    accepted = n if n > 0 else 1
    # The request advanced: the next step verifies at the new committed length.
    for req in batch.reqs:
        req.kv.kv_committed_len = min(
            req.kv.kv_committed_len + accepted, req.kv.kv_allocated_len
        )
    batch.seq_lens.fill_(batch.reqs[0].kv.kv_committed_len)
    batch.seq_lens_cpu.fill_(batch.reqs[0].kv.kv_committed_len)
    batch.seq_lens_sum = int(batch.seq_lens.sum())
    return accepted


def report(times: list[float], accepted: list[int], a, rows: int) -> None:
    med = statistics.median(times)
    steps = len(times)
    total_tokens = sum(accepted)
    spec_label = "DSPARK" if not a.no_spec else "none"
    print(
        f"step {med:.3f} ms  mean {statistics.fmean(times):.3f}"
        f"  min {min(times):.3f}  max {max(times):.3f}"
        f"  sd {statistics.pstdev(times):.3f}"
        f"  ({a.tp}x{a.ep}, ctx {a.ctx}, rows {rows}, {spec_label}, n={steps})"
    )
    print(
        f"  accepted/step {total_tokens / steps:.2f} of {rows}"
        f"  -> TPOT {med / (total_tokens / steps):.3f} ms/token"
    )
    print(
        f"  throughput {1000 * total_tokens / sum(times):.1f} tok/s per request"
    )
    if a.no_spec:
        print("  (no spec: TPOT == step, and rows is one)")
    elif a.load_format == "dummy":
        print("  (dummy weights: read step_ms; accepted/step is noise)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(
                {
                    "step_ms": med,
                    "tpot_ms": med / (total_tokens / steps),
                    "accepted_per_step": total_tokens / steps,
                    "mean_ms": statistics.fmean(times),
                    "min_ms": min(times),
                    "max_ms": max(times),
                    "sd_ms": statistics.pstdev(times),
                    "tp": a.tp,
                    "ep": a.ep,
                    "ctx": a.ctx,
                    "rows": rows,
                    "block": a.block,
                    "spec": None if a.no_spec else "DSPARK",
                    "load_format": a.load_format,
                    "steps": steps,
                },
                f,
                indent=2,
            )
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    raise SystemExit(main())
