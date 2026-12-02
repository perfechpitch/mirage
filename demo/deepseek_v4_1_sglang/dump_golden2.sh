#!/bin/bash
# Fresh SGLang golden at the chain's fixture (row 0, position 31906, greedy 4588):
#   * the pools the chain binds (--inputs-dir),
#   * every layer's rows L_NN / L_NN_st / L_NN_in for the prefill's last position and the decode step,
#   * the Engram rows L1 and L14 consume (missing from the 11-26 dump, which stops the chain at L2),
#   * the attention internals o_rope / o_inv / oa / y_part,
#   * the head's logits for the decode step.
# DSV41_DUMP_AT is what gates both records: the prefill's last position (31905) and the decode
# step right after it (31906). Without it the hook accepts the one-token warmup at position 0.
set -u
cd /opt/dlami/nvme/saboxu/mirage/demo/deepseek_v4_1_sglang
export PATH=/opt/dlami/nvme/saboxu/venvs/sglang/bin:$PATH
export LD_LIBRARY_PATH=/opt/dlami/nvme/saboxu/venvs/mirage/lib/python3.12/site-packages/z3/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD/boot
export SGLANG_DSV4_KV_LAYOUT=v41_new SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
export SGL_TP=8 SGLANG_TP_SIZE=8
export STATIC_TOKENS=1
OUT=${OUT:-/tmp/dec_ref2}
export DSV41_DUMP_PREFILL=$OUT
export DSV41_DUMP_LAYERS=1 DSV41_DUMP_STEPS=2 DSV41_DUMP_ATTN_IO=1 DSV41_DUMP_LOGITS=1
export DSV41_DUMP_AT=31905 DSV41_DUMP_DEC_POS=31906
export DSV41_DUMP_MODEL=/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017
unset DSV41_STATIC_ATTN DSV41_STATIC_MOE DSV41_STATIC_MHC DSV41_STATIC_CHECK
rm -rf "$OUT"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 timeout 2400 python -u l2_check.py \
  --model /opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017 \
  --row 0 --tokens 2 --mem-fraction ${MF:-0.40} --engram-config '{"placement": "gpu"}' 2>&1
echo GOLDEN_DUMP_DONE
