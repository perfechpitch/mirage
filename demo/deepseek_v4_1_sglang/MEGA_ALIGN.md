# ds41_mega — aligning DeepSeek-V4.1 B=1 TP8 decode with sgl-nvidia-mega

Branch `ds41_mega` off `d6bf0818`. Reference: `/opt/dlami/nvme/saboxu/sgl-nvidia-mega`
(`docs/models/deepseek_v41.md`, `sgl_nvidia_mega/deepseek_v41/`, `sgl_nvidia_mega/spec_step/`).

## 0. The two architectures are not the same shape, and that decides what ports

| | sgl-nvidia-mega | mirage (this repo) |
|---|---|---|
| execution | ~70 **slots**: one small specialised kernel each, as CUDA-graph nodes, programmatic dependent launch between them | **one persistent megakernel per layer**, 148 CTAs, tasks scheduled onto SMs once (static plan) |
| cross-GPU | Lamport mailboxes: a GEMM epilogue publishes its rows, a consumer stores/polls and folds (hop A / hop B) | `sum_store` writes the exchange buffer, `hc_post_combine` polls the GPUs' slots and folds |
| numerics policy | per-slot: most bitwise, the fast ones **`numerics change`** and validated by eval / relative RMS | bit-exact vs SGLang everywhere so far (the whole FINDINGS ledger is built to keep it) |
| B=1 target | not B=1: DSpark block 5, ~6 rows a step, acceptance 3.51 | B=1 pure decode, one token a step |

**What mega's 3.006 ms step actually is.** `step_p50 3.006 ms` at DSpark block 5 with acceptance 3.51 —
that is one 40-layer pass over ~6 rows, i.e. **~0.67 ms a token**. Its weight stream is amortised over those
6 rows; ours is not. So mega's headline number is not a per-token decode time and cannot be compared with
our 3.52 ms single-row pass. The comparable quantity is its **per-pass** cost (~2.3 ms, `12.62.94`), and the
honest reading is: at one row we are 1.2–1.5x its per-pass cost, and we do not have the speculation that
divides its cost by 4.5.

**A megakernel cannot take a slot-level lever.** `gemm2_reg_pool` (a co-running CTA landing on a fat
kernel's SM), `attn_q_cluster`/`wo_b_publish_split` (cluster split-K) and `hop_a_batch2` (9–16 rows) assume
several kernels are in flight on one SM. Here exactly one CTA per SM exists and the plan is fixed before the
launch, so those port as *task-level* edits only: same work, split wider across the 148 CTAs.

## 1. What the ledger already retired (do not redo)

| item | evidence | verdict |
|---|---|---|
| bit-exact ceiling | `12.62.73` B54: `LB = total_busy/148` is the mean in **all 40 layers**; floor **71.1 us/layer = 2.85 ms**; placement headroom only 18.5 us/layer | 2.0 ms needs **-30 % of work**, not placement |
| placement / balance | `12.62.71` B53, `12.62.73` B54, `12.62.75` B56: 0 moves, inert | closed |
| `indexer_topk` widening | `12.62.108` IT_CTAS=8: ladder flat at ~86 us/layer, 40L hangs; and `12.62.87` shows `indexer_topk 0->36` **runs in parallel with** `sparse_attn 0->49`, so it is off the chain | closed, and explained: **zero wall time was ever available there** |
| precision below 4-bit | `12.62.78` | closed |
| L2 weight prefetch | `12.62.74` | closed |
| FlashMLA splice | `12.62.100`-`105` (4.77–5.48 ms) | closed as an external-node seam |

The one thing all of that leaves is mega's own answer: **stop requiring bit-exactness**. Its fastest slots
(`swapab_h8`/`wo_a_g1`, `wo_b_publish_split`, `attn_q_cluster`, `target_lm_head_mxfp8`, `moe_balanced`,
`attn_core_lean`) are explicitly `numerics change`, checked against fp64 / evals rather than bitwise. That is
the charter of this branch.

## 2. The four lanes, mapped

Each lane keeps a **default-off flag** so the 3.52 ms bit-exact baseline stays reproducible for A/B.

### A — hop: publish from the epilogue, fold in the consumer (`hop_a`, `hop_b`, `hop_mbar`, `wo_b_publish_split`)

mega: wo_b's GEMM epilogue stores its rows into every rank's mailbox as it finishes a tile; a Lamport
consumer reduces them and runs the mHC post, combine and RMSNorm; hop B does the same for the MoE finalize;
`hop_mbar` crosses the cluster by `st.async` onto mbarriers.

mirage today: `sum_store` (3.9 us) writes the exchange buffer, then `hc_post_combine` (grid (4,1,1))
publishes/observes an `ssq` lattice through global memory. `12.62.76`: **76 % of `hc_post_combine` is the TP
all-reduce landing**, and `12.62.72`: real work 12.7 us on 4 of 256 threads, pinned at `Q = 4` by the fp32
grouping of the sum of squares.

Ports as: (1) `st.async` the 4 `ssq` partials into peer CTAs' smem + mbarrier instead of the global
publish/poll — **bit-exact**, because the same 4 partials in the same order; needs the 4 CTAs co-located in
one cluster (`runtime.cuh` already has `cluster.b64` / `shared::cluster` mbarriers). Ceiling `12.62.72`:
12.7 -> ~7 us. (2) The publish itself inside wo_b's epilogue — the larger win, but it moves a node and is
`numerics change` at the edges.
Expected: -5 us/layer bit-exact (0.2 ms) + the `sum_store` link.

### B — attention: one wide core instead of 5 narrow CTAs (`swapab_h8`, `wo_a_g1`, `attn_core_lean`, `attn_cluster_merge`)

mirage today: `sparse_attn` grid `(1,1,1)` on a window layer (29 us) and `(1,1,5)` on an index layer
(43–49 us). `12.62.86`: 4.2 MFLOP in 43 us = **0.1 TFLOP/s**, latency-bound. `12.62.87`: the head split is
blocked by the 16-row output layout; `12.62.104`: `SA_HEAD_TASK=1` regresses.

Ports as: mega's `attn_core_lean` shape — one launch, cluster merge, sink and inverse RoPE in the kernel.
The existing per-pair exchange (block maxima, `sparse_attn_part`, `sparse_attn_ml`) is the machinery to
generalise from pairs to window positions; `12.62.87` calls that the same edit class.
Expected: `12.62.88` 21–25 us/layer (**0.85–1.0 ms**, the largest single item). `numerics change` at the
`O = O sc0 sc1 + O_pair` last bits.

### C — indexer (`attn_indexer`, `attn_indexer_narrow`, `attn_indexer_fused`, `attn_indexer_logits_q6`)

mega: logits + top-k in one cluster launch at 1–8 rows; the paged q6 kernel streams the index K once per
step.

mirage today: `indexer_score` 63 CTAs x 9.88 us, `indexer_topk` 1 CTA x 31–42 us. **Measured off the
chain** (`12.62.87`: both start at 0, `indexer_topk` ends at 36 inside `sparse_attn`'s 0->49), which is why
`IT_CTAS=8` bought nothing. Value comes only from the index layer's `sparse_attn` being wider (lane B) —
fusing score+topk is a node deletion, not a chain shortening.
Expected: ~0 as a separate lane. **Deprioritised**; the same code path is reached through lane B.

### D — MoE (`gate_route_quant`, `shared_fold`, `shared_fold_quant`, `gemm2_pipe`)

mirage today: `topk_route` (1 CTA, 11–12 us) then `swiglu_moe_experts` (grid (148,1,1), 22.5 us mean /
59.2 max, **39.5 % of all SM time**, and `12.62.79` puts it at its own bandwidth floor). `act_quant` is
~6 us mean and already off the chain.

Ports as: `shared_fold` — the shared expert's gate_up epilogue writes the clamped SwiGLU and `down_proj`'s
MXFP8 input, deleting `silu`/`act_quant` nodes for the shared half; `gate_route_quant` — the router launch
also writes the routed input's MXFP8 quant, so the MoE half forks no quant stream. Both are node deletions
in a megakernel (SM-time, not latency), which is what the 2.85 ms floor is made of.
Expected: the only lane that can move `total_busy` by more than a few us/layer.

## 3. Order

1. **A/`hop_mbar`** — contained, bit-exact, one file + a co-location constraint; validates that a cluster
   exchange works inside this megakernel.
2. **B/`attn_core_lean` shape** — the largest single item, and it is what makes the index layers stop
   costing +35.6 us.
3. **D/`shared_fold`, `gate_route_quant`** — SM-time, against the 2.85 ms floor.
4. **C** — only as part of B.

## 4. Measurement protocol (per lane)

- A arm is **3.519 ms** (recorded, `12.62.106`, GRAPH_PDL=0, SMAX=6, B40a MOVE/SPREAD). Do not re-run it.
- 8L smoke first (`--layers 8`), then 40L, same `--reps/--warmup` on both sides (the 1-layer sensitivity of
  `12.59.13` is a warmup artefact, not a kernel property).
- Per-layer marginal cost stays ~82–88 us (`12.62.108` ladder); anything that claims a win must show it in
  the 40L median, not in an 8L number.
- Correctness: `DSV41_E2E_SIG=1` fingerprints for every bit-exact lane. For a `numerics change` lane, the
  ledger entry quotes the observable (per-layer output RMS vs the bit-exact arm) and the argmax/token check;
  "bitwise" must not be claimed.
- `MIRAGE_STATIC_BUILD_CACHE` per flag set, cleared after any `.cuh` edit (`12.62.108` trap).

## 5. The weight bytes at B=1 — computed from the checkpoint, not estimated

Read from `model.safetensors.index.json` + each shard's header (dtype and shape per tensor), not from a run:

| | full | **per rank (TP8)** |
|---|---|---|
| all 40 layers | 498.7 GB | **62.3 GB** |
| one ordinary layer (L5, `reuse`) | 7.390 GB | **0.924 GB** |
| — its attention (`wq_a/wq_b/wkv/wo_a/wo_b` + sink/norms) | 126.8 MB | 15.8 MB |
| — its MoE (`ffn.*`: 384 experts + 1 shared) | 7,258.8 MB | 907.4 MB |
| an index layer (L2, `full_r2`) | 7.406 GB | 0.926 GB |
| `head.weight` | 1,323.8 MB (bf16) | 165.5 MB |

Per expert matrix: `moe_intermediate_size` 2304 x `hidden_size` 5120 at MXFP4 + a UE8M0 scale per 32 = 6.27 MB;
w1 + w3 + w2 = **18.8 MB an expert**, x 384 = 7.2 GB, which is the 907.4 MB x 8 above to 0.2 %.

**The B=1 read set is 6 of 384 experts** (`num_experts_per_tok` 6, `n_shared_experts` 1, `index_topk` 512,
`sliding_window` 128 from `config.json`). So a layer's *traffic* is not 0.924 GB:

- 6 routed x 18.8 MB = 113 MB, plus the shared expert's 3 matrices at e4m3 = 35.4 MB, plus 16 MB of attention
  = **~164 MB a layer**, per rank.
- B59 (`12.62.79`) measured the MoE half directly: **122 MB a rank a layer**, 825 KB an SM, in 10.46 us =
  79 GB/s an SM, **11.6 TB/s aggregate**. That is the machine's rate (B300 SXM6, 275 GB, 3,996 MHz
  memory clock), and 4.9 GB x 40 would be 0.42 ms of the step.

This is why the 39.5 % swiglu share of SM-time is not a bandwidth figure but an *occupancy* figure: the payload
is 10.46 us of a 28.1 us task (`12.62.70`), and the 122 MB is already fully overlapped with the MMA (B59).
The other 17.6 us a task is what a 2.0 ms step has to attack.

**The head is the one clean byte lever, and it is 165 MB a rank.** `head.weight` is bf16 in the checkpoint and
`gather_f32` needs one row a token, so the shard streams 165.5 MB a rank a step against a 20 KB result. At
8 bits with a UE8M0 scale per 32 columns (mega's `target_lm_head_mxfp8`) it is 83 MB; the codes are the bf16
values rounded to 8 bits of mantissa, so this is a `numerics change` lane, judged by the greedy token.

### 5.1 What this does to the bound

`12.62.73`'s 2.85 ms is `total_busy / 148` measured **with the current work content**, so it is not a
hardware bound and 2.0 ms does not contradict it — but the route to a lower one is explicit:

| layer's 148 x 88 us = 10,500 us of SM-time | us | share |
|---|---|---|
| `swiglu_moe_experts` (148 tasks x 28.1) | 4,160 | 39.5 % |
| — of which payload `run_dynamic` (10.46 a task, at 11.6 TB/s) | 1,548 | 14.7 % |
| — of which `switch` + `table` (12.62.79's fixed cost) | 577 | 5.5 % |
| — **balance: not accounted for by the four stamped phases** | **~2,035** | **19.4 %** |
| everything else (GEMMs, attention, quant, mHC) | 6,363 | 60.5 % |

50 us a layer is 7,400 us. The only line big enough to matter on its own is the 2,035 us that the phase stamps
do not explain — 11.5 us a task of the 28.1 busy, measured at 40 layers (`12.62.70`) but only 16.74 us of
stamped phases at 8 (B59). That gap is the next measurement, and it is a 0.5 ms question: if it is entry and
queue-claim cost, it is removable; if it is a cross-rank wait it is the hop (lane A).

**Do not read the weight bytes as a lever.** 6-of-384 experts is already the B=1 structure; the traffic is at
the machine's rate; `12.62.78` closed precision. The payload is 15 % of the SM-time. What is left is the
occupancy of the 148 CTAs around that payload.
