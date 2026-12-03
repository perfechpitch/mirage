"""A runner that is not a ModelRunner: only the attributes DSV4's backend reads.

SGLang's own attention test kit does the same thing for the same reason
(``sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py``,
``MockDSV4ModelRunner``): ``ModelRunner.__init__`` needs a server, a published
process config and a real model load, while ``DeepseekV4AttnBackend.__init__``
needs twelve attributes. This class supplies those twelve at production sizes so
the real backend, the real KV pools and the real kernels can run in this process
with no scheduler above them.

Sizes are this model's, not the test kit's: page 256, SWA window 128, C4 and C128
sub-pools for the compression ratios the checkpoint declares, and a KV pool sized
from ``--ctx`` rather than from a memory fraction.

One rank at a time. A TP8 step nominally spans eight processes; what this measures
is one rank's work, which is what a lockstep step costs per rank, and what the
per-kernel benches in ``benchmark/`` measure too. The collectives that would join
the eight (the mHC all-reduce, the FFN post) are left to the caller to account for.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

DSV4_PAGE_SIZE = 256
DSV4_SWA_WINDOW = 128


class RunnerShim:
    """The twelve attributes ``DeepseekV4AttnBackend`` reads, at production sizes."""

    def __init__(
        self,
        *,
        model_config,
        device: str,
        tp_size: int,
        ep_size: int,
        attention_backend: str,
        kv_cache_dtype: str,
        context_len: int,
        max_num_reqs: int = 1,
        page_size: int = DSV4_PAGE_SIZE,
        compression_ratios: list[int] | None = None,
        start_layer: int = 0,
        end_layer: int | None = None,
        speculative_algorithm: str | None = None,
        disable_cuda_graph: bool = True,
    ):
        self.device = device
        self.gpu_id = 0
        self.canary_manager = None
        self.page_size = page_size
        self.model_config = model_config
        self.dtype = torch.bfloat16
        self.kv_cache_dtype = torch.bfloat16
        self.kv_cache_dtype_str = kv_cache_dtype
        self.prefill_attention_backend_str = attention_backend
        self.decode_attention_backend_str = attention_backend
        self.draft_attention_backend = None

        # The published process config: the backend reads it for the parallel
        # widths and the schedule reads it for the page size.
        self.server_args = get_context().override_server_args(
            attention_backend=attention_backend,
            chunked_prefill_size=-1,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(
                    backend=Backend.DISABLED if disable_cuda_graph else Backend.FULL
                ),
                prefill=PhaseConfig(backend=Backend.DISABLED),
            ),
            disable_radix_cache=False,
            disaggregation_mode=None,
            dp_size=1,
            enable_deterministic_inference=False,
            enable_mis=False,
            is_embedding=False,
            kv_cache_dtype=kv_cache_dtype,
            max_running_requests=max_num_reqs,
            pp_size=1,
            revision=None,
            speculative_algorithm=speculative_algorithm,
            speculative_eagle_topk=0,
            speculative_num_draft_tokens=0,
            speculative_num_steps=0,
            tp_size=tp_size,
            ep_size=ep_size,
            device=device,
            mem_fraction_static=0.8,
        ).install()

        # ``compression_ratios`` is per layer, in layer order: the pool derives each
        # stage's ratios, the C4/C128 sub-pools and the ratio-1/2 low-ratio sources
        # from it, so the sorted distinct set is not enough. Ratio 1 and 2 layers
        # share a kv_source layer's pool (``sources_by_ratio``), which is why
        # ``full_size`` has to be the full pool size.
        self.compression_ratios = list(compression_ratios or [0])
        self.start_layer = start_layer
        self.end_layer = end_layer
        ratios = set(self.compression_ratios)
        swa_size = context_len
        self.req_to_token_pool = ReqToTokenPool(
            size=max_num_reqs,
            max_context_len=context_len,
            device=device,
            enable_memory_saver=False,
        )
        self.token_to_kv_pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=max_num_reqs,
            swa_size=swa_size,
            c4_size=1 + swa_size // 4,
            c128_size=1 + swa_size // 128,
            c4_state_pool_size=max_num_reqs,
            c128_state_pool_size=max_num_reqs,
            page_size=page_size,
            swa_page_size=page_size,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.bfloat16,
            c128_state_dtype=torch.bfloat16,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=len(self.compression_ratios),
            device=device,
            enable_memory_saver=False,
            compression_ratios=self.compression_ratios,
            sliding_window=DSV4_SWA_WINDOW,
            start_layer=start_layer,
            end_layer=end_layer,
            kv_source_layers=getattr(model_config.hf_config, "kv_source_layer_ids", []),
            # Full locs are the identity-mapped SWA locs below, so the c1/c2
            # latent pools (slot = loc // ratio) only need to span swa_size.
            full_size=swa_size,
        )
        identity = torch.arange(swa_size, dtype=torch.int64, device=device)
        self.token_to_kv_pool.register_mapping(identity)
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=page_size,
            hands_out_virtual_ids=False,
            state_id_spaces=lambda: {},
            request_id_spaces=lambda: {},
        )
        self.runner_ids = RunnerIds(
            req_to_token=self.req_to_token_pool.req_to_token,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            token_to_kv_pool=self.token_to_kv_pool,
            page_size=page_size,
            device=device,
        )
        self.attention_chunk_size = None
        self.hisparse_coordinator = None
        self.init_new_workspace = False
        self.is_hybrid_swa = False
        self.sliding_window_size = DSV4_SWA_WINDOW
        self.use_mla_backend = True
        self.is_draft_worker = False
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            speculative_algorithm
        ) if speculative_algorithm else SpeculativeAlgorithm.NONE
        self._kernel_warmed_up = True
        self.max_total_num_tokens = swa_size

    # The optional hybrid backends ask; DSV4 is not one.
    hybrid_gdn_config = None
    hybrid_lightning_config = None
    kimi_linear_config = None
    linear_attn_model_spec = None
    mamba2_config = None
    mambaish_config = None
