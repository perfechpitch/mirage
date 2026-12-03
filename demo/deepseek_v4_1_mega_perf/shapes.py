#!/usr/bin/env python3
"""The DeepSeek-V4.1-Flash shapes this branch's mega numbers are measured at.

Read from the checkpoint's config.json, so a width on a command line can be traced to
the model rather than to a previous run's default. Defaults are the topology this
branch measures: attention TP8, MoE TP4 x EP2 (the two-tray `tp8` arm of
`benchmark/ab_serve.sh`), batch 1 with DSpark block 5, i.e. 6 verify rows.

    demo/deepseek_v4_1_mega_perf/shapes.py [--checkpoint DIR] [--tp 8] [--ep 2] [--block 5]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

DEFAULT_CKPT = os.environ.get(
    "MEGA_PERF_CKPT", "/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017"
)


def shapes(ckpt: Path, tp: int, ep: int, block: int) -> list[tuple[str, str, str]]:
    c = json.loads((ckpt / "config.json").read_text())["text_config"]
    rows = block + 1  # a verify step is the draft block plus the target row
    heads = c["num_attention_heads"]
    experts = c["n_routed_experts"]
    # The MoE GEMMs are TP4 within a tray in both topologies, so the EP degree is what
    # decides a rank's expert window, not tp.
    moe_tp = 4
    return [
        ("verify rows", str(rows), f"bs1, dspark_block_size {block} + 1"),
        ("attention TP", str(tp), f"--tp {tp}"),
        ("attention heads / rank", str(heads // tp), f"{heads} heads"),
        ("head_dim x rope", f"{c['head_dim']} x {c['qk_rope_head_dim']}", "MLA"),
        ("wo_a groups / rank", str(max(1, c["o_groups"] // tp)), f"o_groups {c['o_groups']}"),
        ("hidden (K of GEMM2)", str(c["hidden_size"]), "hidden_size"),
        ("moe inter (per-token N)", str(c["moe_intermediate_size"]), "moe_intermediate_size"),
        ("MoE TP", str(moe_tp), "routed GEMMs inside a tray"),
        ("experts EP", str(ep), f"--ep-size {ep}"),
        ("local experts / rank", str(experts // ep), f"{experts} routed, window of {experts // ep}"),
        ("top-k", str(c["num_experts_per_tok"]), "num_experts_per_tok"),
        ("layers", str(c["num_hidden_layers"]), "num_hidden_layers"),
        ("shared expert inter / rank", str(c["moe_intermediate_size"] // tp), f"n_shared_experts 1, over tp {tp}"),
        ("q_lora_rank / o_lora_rank", f"{c['q_lora_rank']} / {c['o_lora_rank']}", "wqkv_a, wo_a"),
        ("lm head N / rank", str(c["vocab_size"] // tp), f"{c['vocab_size']} over world {tp}"),
        ("index top-k", str(c["index_topk"]), f"index_head_dim {c['index_head_dim']}"),
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--ep", type=int, default=2)
    p.add_argument("--block", type=int, default=5)
    a = p.parse_args()
    ckpt = Path(a.checkpoint)
    table = shapes(ckpt, a.tp, a.ep, a.block)
    width = max(len(k) for k, _, _ in table)
    print(f"# {ckpt.name}  tp{a.tp} ep{a.ep}  bs1 (verify {a.block + 1} rows)")
    for k, v, why in table:
        print(f"{k:<{width}}  {v:<14}  {why}")


if __name__ == "__main__":
    main()
