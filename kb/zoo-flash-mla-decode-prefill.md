---
id: zoo-flash-mla-decode-prefill
title: Kernel Zoo — DeepSeek Compressed-KV MLA (512+64 Latent Space) Decode & Prefill
backend: generic
card_type: technique-card
stage: q2_refine
requires_signals: [mla_latent_kv]
cost_veto: Specific to 512-dim compressed-KV MLA (kv_lora_rank=512 + rope=64). Standard D<=256 GQA/SWA decode MUST use 1 single-BF16 tl.dot for QK^T and 1 single-BF16 tl.dot for PV — NEVER copy Dual-BF16 q_lo/p_lo splitting onto standard GQA (doubles WMMA/Tensor Core ops 2x-4x for zero accuracy benefit).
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

- **COST_VETO (Do NOT over-apply to standard GQA/SWA)**: Standard `D <= 256` GQA / sliding-window decode attention works natively with **one BF16 `tl.dot(qn_bf16, tl.trans(kn_bf16))` and one BF16 `tl.dot(p.to(tl.bfloat16), v_bf16)`** accumulated in `fp32`. Do **NOT** split `q` or `p` into `hi + lo` residual limbs on `D <= 256` attention (it doubles `tl.dot` count from 2 to 4 and inflates VGPR spills). Reserve Dual-BF16 `p_hi + p_lo` strictly for `D_V = 512` MLA or cases that explicitly failed `FAIL_CHECK` tolerance (see `karsi::generic.triton.dual-bf16-residual-mma`).
- **Shared latent KV reuse (`BLOCK_H=16`, `kv_lora_rank=512`)**: Pack `BLOCK_H=16` query heads into one CTA `tl.dot` tile so each `[512] ckv + [64] kpe` vector is loaded once from HBM and reused 16x; on 64 KiB/CTA targets (`gfx1100`, MACA) keep `BLOCK_N <= 32, num_stages=1` and pass explicit input strides (`q_nope.stride(0)`).
- **Split-KV parallelism & variable-length prefix**: When `batch * grid_h` under-fills device CUs/SMs, split valid KV blocks across `SPLIT` CTAs and combine partial `(acc, m, l)` / `LSE` in `fp32` (guarding empty splits `m == -inf`). For variable-length `seq_lens: [B]` without `cu_seqlens`, compute offsets via a single masked vector load + `tl.sum` rather than a serial `for j in range(pid_b)` device loop.
- **5D paged KV pointer arithmetic**: For vLLM packed `k_cache [num_blocks, num_kv_heads, head_size // x, block_size, x]`, compute `d_hi = d_offs // X_PACK` and `d_lo = d_offs % X_PACK` directly in global pointer offsets to eliminate `.permute().contiguous()` HBM copies.
