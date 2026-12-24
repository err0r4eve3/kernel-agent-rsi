---
id: zoo-flash-mla-decode-prefill
title: Kernel Zoo — FlashMLA Decode vs Prefill Regimes
backend: generic
tags: [flash_mla, mla, deepseek, decode, prefill, split-kv, paged-kv, attention]
---
# Kernel Zoo: FlashMLA Decode vs Prefill

- **Shared latent KV**: Multi-head Latent Attention (MLA) stores one compressed KV latent vector per token across all query heads. During decode (`seq_q = 1`), arithmetic intensity scales with `num_heads_q / kv_dtype_bytes` — low `num_heads_q` (or BF16 KV) is memory-bandwidth-bound, while high `num_heads_q` with FP8 KV crosses the ridge point into compute-bound.
- **Split-KV parallelism**: When `batch * num_heads_q` does not saturate all CUs/SMs in a single wave, split `seq_kv` across CTAs, store partial `(out, lse)` per split, and fuse or run a small combine pass. Do NOT split KV if `waves > 2` and combine overhead dominates.
- **Double-buffered paged KV loads**: Overlap asynchronous global-to-shared prefetch of paged KV block `k+1` with MMA/dot-product math on block `k`.
- **Triton MLA & 5D Paged GQA decode (`kv_lora_rank=512, qk_rope_head_dim=64`, vLLM `x`-packed KV cache)**: Group query heads (`BLOCK_H=16` for MLA, or `BLOCK_G = max(16, num_q_heads // num_kv_heads)` per KV head for GQA) with `tl.dot` so all grouped heads share one KV load. Split `D_V=512` into `4 x 128` chunks plus `ROPE=64` to stayspill-free. For `P @ V` where `P` is FP32 and `V` is BF16, use **Dual-BF16 residual splitting** (`p_hi = p.to(bf16); p_lo = (p - p_hi.to(fp32)).to(bf16); acc += tl.dot(p_hi, v) + tl.dot(p_lo, v)`): this reuses `v` already in registers/SRAM (1 HBM read) while delivering `16+` significand bits (`<1e-5` error, zero `signed_ulp_bias`) at Tensor Core speed. For vLLM 5D `k_cache [num_blocks, num_kv_heads, head_size // x, block_size, x]`, compute `d_hi = d_offs // X_PACK` and `d_lo = d_offs % X_PACK` directly in global pointer offsets to eliminate `.permute().contiguous()` HBM copies.
- **Shape-specialized dispatch**: Decode and prefill optima frequently exhibit mixed effects across shapes. Bank both specialists in `Archive.PerCaseBest` and synthesize `dispatch_router.h` via `bench router-fit`.
