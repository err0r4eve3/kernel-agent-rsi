---
id: zoo-flash-mla-decode-prefill
title: Kernel Zoo — DeepSeek Compressed-KV MLA (512+64 Latent Space) Decode & Prefill
backend: generic
card_type: technique-card
stage: q2_refine
requires_signals: [mla_latent_kv]
cost_veto: Specific to 512-dim compressed-KV MLA (kv_lora_rank=512 + rope=64). For standard GQA/SWA decode, follow the snapshot's Judge Contract precision probe to choose single-BF16 vs Dual-BF16 hi+lo splitting instead of assuming one fixed precision across all evaluators.
bottleneck_tags: [MEM_BANDWIDTH_BOUND, COMPUTE_TENSOR_BOUND]
when_narrow: DeepSeek MLA operators with shared compressed kv_lora_rank=512 ckv_cache + 64-dim kpe_cache
summary: Shared 512+64 latent KV head grouping (BLOCK_H=16), Split-KV wave saturation, and 5D paged pointer arithmetic for DeepSeek MLA.
tags: [flash_mla, mla, kv_lora_rank, ckv, kpe, deepseek, decode, prefill, split-kv, paged-kv]
derived_from: [mla_paged_decode, mla_decode_attention, mla_paged_prefill_causal, mla_ragged_prefill_causal]
status: measured
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not apply MLA-512 latent KV layouts to standard GQA/MHA operators without shared latent K/V tensors."
when_guard: "op_class in ['attention', 'other']"
---

# Kernel Zoo: DeepSeek Compressed-KV MLA (`kv_lora_rank=512`)

- **COST_VETO (Match precision to the Judge Contract)**: Do not hard-code single-BF16 or Dual-BF16 across all attention operators. Check the snapshot's Judge Contract precision probe: use single-BF16 `tl.dot` when single-BF16 passes the certified interval gate, and use Dual-BF16 `hi + lo` splitting on FP32 intermediates (`q`, `p`) whenever the gate rejects single-BF16 (see `karsi::generic.triton.dual-bf16-residual-mma`).
- **Shared latent KV reuse (`BLOCK_H=16`, `kv_lora_rank=512`)**: Pack `BLOCK_H=16` query heads into one CTA `tl.dot` tile so each `[512] ckv + [64] kpe` vector is loaded once from HBM and reused 16x; on 64 KiB/CTA targets (`gfx1100`, MACA) keep `BLOCK_N <= 32, num_stages=1` and pass explicit input strides (`q_nope.stride(0)`).
- **Split-KV parallelism & variable-length prefix**: When `batch * grid_h` under-fills device CUs/SMs, split valid KV blocks across `SPLIT` CTAs and combine partial `(acc, m, l)` / `LSE` in `fp32` (guarding empty splits `m == -inf`). For variable-length `seq_lens: [B]` without `cu_seqlens`, compute offsets via a single masked vector load + `tl.sum` rather than a serial `for j in range(pid_b)` device loop.
- **5D paged KV pointer arithmetic**: For vLLM packed `k_cache [num_blocks, num_kv_heads, head_size // x, block_size, x]`, compute `d_hi = d_offs // X_PACK` and `d_lo = d_offs % X_PACK` directly in global pointer offsets to eliminate `.permute().contiguous()` HBM copies.
