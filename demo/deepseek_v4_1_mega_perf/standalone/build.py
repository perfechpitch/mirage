#!/usr/bin/env python3
"""Build the model, its weights and its KV pools with no server above them.

Three things decide whether a TPOT is reachable from here, and this checks all
three in one run:

1. ``get_model`` is a library call (``model_config``, ``load_config``,
   ``device_config``) and does not need a runner, a scheduler or a process group.
2. ``load_format=dummy`` gives this model's weights at this model's shapes without
   reading 510 GB, so a step can be timed before the weights matter.
3. One rank of TP8 can be *shaped* as TP8 while the process group is one process,
   which is what makes a single-GPU per-rank timing honest: the collectives that
   would join eight ranks are what a single rank does not do.

    run.sh build.py --tp 8 --ep 2 [--load-format dummy|safetensors]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CKPT = os.environ.get(
    "MEGA_PERF_CKPT", "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--ep", type=int, default=2)
    p.add_argument("--load-format", default="dummy")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_loader import get_model
    from sglang.srt.runtime_context import get_context, get_parallel

    # The rank's shard: TP8 attention, EP2 experts. Shape the parallel context as
    # the real group would be; there is no group to join.
    get_parallel().override(
        tp_size=a.tp,
        tp_rank=0,
        attn_tp_size=a.tp,
        attn_tp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
    ).__enter__()

    server_args = get_context().override_server_args(
        model_path=CKPT,
        tp_size=a.tp,
        ep_size=a.ep,
        device=a.device,
        attention_backend="flashmla",
        dtype="bfloat16",
        quantization="fp8",
        kv_cache_dtype="fp8_e4m3",
        load_format=a.load_format,
    ).install()
    model_config = ModelConfig.from_server_args(server_args, model_path=CKPT)
    print(
        f"config: layers={model_config.num_hidden_layers}"
        f" hidden={model_config.hidden_size}"
        f" quant={model_config.quantization}"
        f" dtype={model_config.dtype}"
    )

    load_config = LoadConfig(load_format=a.load_format)
    device_config = DeviceConfig("cuda", gpu_id=0)

    t0 = time.perf_counter()
    with torch.device(a.device):
        model = get_model(
            model_config=model_config,
            load_config=load_config,
            device_config=device_config,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    nparams = sum(x.numel() for x in model.parameters())
    nbytes = sum(x.numel() * x.element_size() for x in model.parameters())
    print(
        f"model: {type(model).__name__}  {nparams/1e9:.2f} G params"
        f"  {nbytes/1e9:.1f} GB of tensors  built in {dt:.1f} s"
    )
    inner = getattr(model, "model", model)
    print(
        f"layers: {len(inner.layers)}"
        f"  [{inner.start_layer}..{inner.end_layer})"
        f"  mtp={hasattr(inner, 'mtp')}"
    )
    attn0 = inner.layers[0].self_attn
    print(
        f"layer0 attn: heads={attn0.n_local_heads} groups={attn0.n_local_groups}"
        f" ratio={attn0.compress_ratio} wo_b={type(attn0.wo_b).__name__}"
    )
    mlp0 = inner.layers[0].mlp
    print(
        f"layer0 mlp: {type(mlp0).__name__}"
        f" experts={type(getattr(mlp0, 'experts', None)).__name__}"
        f" topk={type(getattr(mlp0, 'topk', None)).__name__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
