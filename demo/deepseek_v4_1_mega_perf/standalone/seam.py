#!/usr/bin/env python3
"""Does the seam hold? Build the real DSV4 backend on the shim and run one step.

This is the checkpoint the driver is built on: if ``DeepseekV4AttnBackend``
constructs and its ``forward`` returns the right shape with no scheduler, no
process group and no model load, then the only things left between here and a
TPOT are the weights, the step loop and the timer.

    python demo/deepseek_v4_1_mega_perf/standalone/seam.py [--tp 8] [--ctx 8192]
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CKPT = os.environ.get(
    "MEGA_PERF_CKPT", "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--ep", type=int, default=2)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--rows", type=int, default=6)
    a = p.parse_args()

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_context, get_parallel

    from shim import DSV4_PAGE_SIZE, DSV4_SWA_WINDOW, RunnerShim

    # One rank of a TP group: the backend resolves its attention TP at build.
    heads_per_rank = 64 // a.tp
    get_parallel().override(
        attn_tp_size=a.tp, attn_tp_rank=0, attn_cp_size=1, attn_cp_rank=0
    ).__enter__()

    server_args = get_context().override_server_args(
        model_path=CKPT,
        tp_size=a.tp,
        ep_size=a.ep,
        device="cuda:0",
        attention_backend="flashmla",
    ).install()
    model_config = ModelConfig.from_server_args(server_args, model_path=CKPT)
    print(
        f"config: hidden={model_config.hidden_size} heads={model_config.num_attention_heads}"
        f" head_dim={model_config.head_dim} ratios={model_config.hf_text_config.compress_ratios}"
    )

    # The ratios this checkpoint compresses to, one entry per layer. The pool
    # derives each stage's sub-pools and the ratio-1/2 source mapping from the
    # per-layer list, so the sorted distinct set is not enough.
    all_ratios = list(model_config.hf_text_config.compress_ratios)
    target_layers = model_config.hf_text_config.num_hidden_layers
    ratios = all_ratios[:target_layers]
    print(f"pool ratios: {sorted(set(ratios))} over {len(ratios)} layers")

    shim = RunnerShim(
        model_config=model_config,
        device="cuda:0",
        tp_size=a.tp,
        ep_size=a.ep,
        attention_backend="flashmla",
        kv_cache_dtype="fp8_e4m3",
        context_len=a.ctx + 512,
        max_num_reqs=1,
        compression_ratios=ratios,
        start_layer=0,
        end_layer=target_layers,
    )
    print(
        f"pool: swa={shim.token_to_kv_pool.swa_size}"
        f" page={shim.page_size} ratios={shim.token_to_kv_pool.present_ratios}"
    )

    backend = DeepseekV4AttnBackend(shim)
    print(f"backend built: {type(backend).__name__}  trtllm={backend.trtllm_attn}")

    # One request, one decode row, SWA-only: the SWA window is written and read.
    seq_len = DSV4_SWA_WINDOW + a.rows
    req_to_token = shim.req_to_token_pool.req_to_token
    req_to_token[0, :seq_len] = torch.arange(seq_len, dtype=torch.int64, device="cuda:0")
    # A decode batch's out_cache_loc is one slot per request, not per row.
    out_cache_locs = torch.tensor([seq_len - 1], dtype=torch.int64, device="cuda:0")
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=1,
        input_ids=torch.zeros(1, dtype=torch.int64, device="cuda:0"),
        req_pool_indices=torch.zeros(1, dtype=torch.int32, device="cuda:0"),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device="cuda:0"),
        seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
        out_cache_loc=out_cache_locs,
        seq_lens_sum=seq_len,
        positions=torch.tensor([seq_len - 1], dtype=torch.int64, device="cuda:0"),
    )
    shim.runner_ids.bind_own_plan(batch)
    backend.init_forward_metadata(batch)
    print(f"metadata: {type(backend.forward_metadata).__name__}")

    q = torch.randn(
        a.rows, heads_per_rank, 512, dtype=torch.bfloat16, device="cuda:0"
    )
    # The backend keys its per-layer state off a RadixAttention: layer id, head
    # counts, the softmax scale and the v head dim.
    from sglang.srt.layers.radix_attention import RadixAttention

    layer = RadixAttention(
        num_heads=heads_per_rank,
        head_dim=512,
        scaling=512**-0.5,
        num_kv_heads=1,
        layer_id=0,
        v_head_dim=512,
        sliding_window_size=DSV4_SWA_WINDOW,
    )
    with torch.no_grad():
        o = backend.forward(
            q=q,
            k=q,
            v=q,
            layer=layer,
            forward_batch=batch,
            compress_ratio=0,
            attn_sink=torch.zeros(
                heads_per_rank, dtype=torch.float32, device="cuda:0"
            ),
            save_kv_cache=False,
        )
    print(f"forward: q {tuple(q.shape)} -> o {tuple(o.shape)} dtype {o.dtype}")
    print(f"finite: {bool(torch.isfinite(o.float()).all())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
