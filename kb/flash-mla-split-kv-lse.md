---
id: flash-mla-split-kv-lse
title: Kernel Zoo — FlashMLA Split-KV, LSE Merge, FP8 NoPE/RoPE & Numerical Triage
backend: generic
tags: [flash_mla, split-kv, lse, fp8, rope, nope, vertical-split, numerical-diag]
---
# Kernel Zoo: FlashMLA Split-KV & Numerical Triage

- **Mixed-precision latent accounting**: Model MLA KV bytes separately as `d_nope * kv_dtype_bytes + d_rope * rope_dtype_bytes + ceil(d_nope/128) * 4` (for FP8 scale factors).
- **Split-KV trade-off**: When `wave_efficiency < 0.65` and `seq_kv >= 512`, split `seq_kv` across CTAs (e.g. `suggested_num_splits` from `attention-roofline`), writing FP32 partial `(O, LSE)` only when overhead stays under 15% of HBM traffic.
- **Vertical accumulator split (`O_L / O_R`)**: Partition wide output tiles (e.g. `d_v = 512`) into two halves across warps/warpgroups to keep register pressure below spill thresholds.
- **Numerical failure triage (`diag numerical`)**:
  - `CONSTANT_SCALE_ERROR`: check `1/sqrt(d)`, missing `LOG2E` after switching `expf -> exp2f`, or Split-KV LSE rescale factor.
  - `BOUNDARY_TAIL_ERROR`: check non-multiple-of-`BLOCK_N` tail masking and DSA sparse top-K `-1` sentinel guards.
  - `WARP_OR_SPLIT_REDUCTION_ERROR`: check 64-lane shuffle offset `32` and partial-LSE combine order.
