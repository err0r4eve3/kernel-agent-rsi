---
id: rdna3-deltanet-paged-attn-experiments
title: RDNA3 single-wave DeltaNet recurrence and coalesced paged attention
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/rdna3-common-ops-lessons.md]
stage: q2_refine
tags: [deltanet, linear-attention, paged-attention, flash-attention, gqa, gated_delta_rule_update, paged_attention_decode, unified_attention]
derived_from: [gated_delta_rule_update, paged_attention_decode, unified_attention]
summary: Use single-wave32 register-resident recurrence for DeltaNet, coalesced [BS,BD] K loads with scalar block IDs and FP16 P@V in paged prefill, and avoid ROCm dot(16x16, trans(128x16)).
boundary: "gfx1100 wave32 (ROCm 7.2, Triton 3.5.1). Verify FP32 state tolerances and BF16 rounding limits on large outputs."
---

# DeltaNet recurrence and paged attention on gfx1100

- **gated_delta_rule_update**. Precompute L2-normalized `q * scale`, `k`, `decay`, and `beta` once in lightweight kernels, then run a column-sliced register-resident recurrence with `BV=8, num_warps=1` (89 regs, 0 spills). A single wave32 eliminates cross-warp LDS barriers across thousands of timesteps (1.35x dev / 1.76x holdout faster than `BV=16, num_warps=4`). Avoid casting recurrent state `h` to FP16 in chunked WY when `final_state` requires FP32 `atol=1e-4` (single-FP16 WY drifted 0.013 and spilled 4,124; C=32 Dual-FP16 WMMA WY passed accuracy but was 2.47x slower than single-wave32 recurrence on `T=8192` due to 3x WMMA count and 6 intermediate FP32 buffers).
- **paged_attention_decode**. Index 5D `k_cache` and 4D `v_cache` directly without permute copies. For MHA (`G == 1`), keep `num_warps=4` and `[BS, D]` loads without `.cg`; for GQA (`G > 1`), pack query heads per KV head (`G_PAD = max(16, next_pow2(G))`) into native WMMA and use `NSPLITS=4` when `num_seqs * num_kv_heads <= 32`. **ROCm Triton 3.5.1 hazard**: passing `tl.trans(v_t)` with `v_t` shaped `[128, 16]` into `tl.dot(p[16, 16], tl.trans(v_t))` miscompiled (`max_abs_err=1.77`) on ragged multi-split GQA; load `v` directly as `[BS, D]` for that WMMA call.
- **unified_attention**. Load K natively as coalesced `[BS, BD]` and pass `tl.trans(k)` to `tl.dot` (loading transposed `[BD, BS]` scalarizes memory transactions along the non-contiguous token axis). Step by uniform scalar physical block IDs (`blk = tl.load(bt + bi)`) rather than vector block gather across `BN=64` (vector `blks[None, :]` caused scatter/gather slowdown and 844 spills). Split causal loops into an unmasked interior loop plus a masked diagonal/tail loop, order the grid GQA-first `(num_q_heads, max_q_tiles, num_seqs)` for L2/L3 KV sharing, and keep `BM=64, num_warps=4` (`BM=128, num_warps=8` regressed 2x on `L=11840` from VGPR spills). Never pre-scale Q back into BF16 or cast `P` to BF16 before `P @ V` on large prefill—7-bit BF16 truncation caused 1-ULP (`0.01562`) failures on 1/170M elements; scale `QK` in FP32 and cast `P, V` to FP16 (10-bit mantissa) for `P @ V` WMMA.
