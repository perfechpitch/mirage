"""A one-request decode batch, the way the scheduler builds one.

A covered step is a DSpark *verify* step, so the batch has to be a speculative
decode batch: one request, ``dspark_block_size + 1`` verify rows, and the
request's KV already committed in the pool. The scheduler builds this from its
request list, its prefix cache and its allocation plan; here it is built directly,
which is the whole point of the standalone path.

What the step reads, and where it comes from:

- ``reqs`` — one ``Req``; the spec worker reads ``req.kv.kv_committed_len``, the
  sampling params, and appends the accepted ids to ``req.output_ids``.
- ``seq_lens_cpu`` / ``seq_lens`` — the committed length, before this step's rows.
- ``out_cache_loc`` — ``rows`` slots the allocator just handed out, one per row.
- ``sampling_info`` — empty per-launch state; the worker fills it.
- ``spec_info`` — the draft input the worker fills on a decode step.

The KV under ``req`` is allocated, not computed: this measures a step, and every
kernel reaches the cache by address. With ``--load-format dummy`` the weights are
random too, so the routing a step's MoE does is synthetic either way; use real
weights when the accept length is what you are after.
"""

from __future__ import annotations

from array import array

import torch


def build_decode_batch(
    *,
    worker,
    ctx: int,
    rid: str = "r0",
    prompt_token: int = 1000,
):
    """One request, ``ctx`` KV committed, ready for a speculative decode step."""
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params import SamplingParams

    mr = worker.model_runner
    device = mr.device
    page = mr.page_size
    rows = mr.decode_num_tokens_per_req()
    need = ctx + rows + page

    allocator = mr.token_to_kv_pool_allocator
    locs = allocator.alloc(need)
    if not isinstance(locs, torch.Tensor):
        locs = torch.as_tensor(locs, dtype=torch.int64, device=device)
    locs = locs.to(device)

    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", [prompt_token] * ctx),
        sampling_params=SamplingParams(temperature=0.0, max_new_tokens=64),
    )
    req.req_pool_idx = torch.tensor([0], dtype=torch.int32, device=device)
    mr.req_to_token_pool.req_to_token[0, :need] = locs
    req.kv.kv_committed_len = ctx
    req.kv.kv_allocated_len = need
    req.fill_ids = array("q", [prompt_token] * ctx)
    req.seqlen = ctx

    batch = ScheduleBatch(
        reqs=[req],
        forward_mode=ForwardMode.DECODE,
        device=str(device),
        req_to_token_pool=mr.req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        model_config=mr.model_config,
        input_ids=torch.full((1,), prompt_token, dtype=torch.int64, device=device),
        req_pool_indices=torch.zeros(1, dtype=torch.int32, device=device),
        req_pool_indices_cpu=[0],
        seq_lens=torch.tensor([ctx], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([ctx], dtype=torch.int32),
        out_cache_loc=locs[ctx : ctx + rows],
        seq_lens_sum=ctx,
    )
    batch.sampling_info = SamplingBatchInfo(
        vocab_size=mr.model_config.vocab_size, device=str(device)
    )
    return batch, rows
