# third_party

Not tracked here. `demo/deepseek_v4_1_sglang/setup_flashmla.sh` clones
deepseek-ai/FlashMLA at `98cea9223f942d0dac14e19a7151da860207d169`, initialises its
cutlass submodule, and applies `demo/deepseek_v4_1_sglang/flashmla_v41_native_kv.patch`.

The fused attention launch includes the patched tree's
`csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh`; `python/mirage/mpk/static_schedule.py`
hashes every `.h/.hpp/.cuh/.inl` file under `csrc` into the build-cache key, so any
change to the tree rebuilds the layers.

`sgl_nvidia_mega` and `mega_sglang_stub` are only used by the opt-in
`DSV41_SA_FLASHMLA_PDL=1` path and are not needed for the default configuration.
