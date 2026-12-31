---
id: rdna3-gemm-moe-occupancy-experiments
title: RDNA3 BK=32 waves_per_eu=2 WMMA occupancy for FP8 GEMM and Fused MoE
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/rdna3-common-ops-lessons.md]
stage: q2_refine
tags: [gemm, fp8, moe, wmma, occupancy, block_scaled_mm, fused_moe]
derived_from: [block_scaled_mm, fused_moe]
summary: Load B/W coalesced as [BN,BK] + tl.trans, fold E4M3FN shift scales, and use BK=32 with num_stages=2 and waves_per_eu=2 to eliminate spills on gfx1100.
boundary: "gfx1100 wave32 (ROCm 7.2, Triton 3.5.1). E4M3FN bitshift assumes finite quantized inputs and FP16 subnormal preservation."
---

# High-occupancy WMMA tiling for block-scaled GEMM and Fused MoE on gfx1100

- **block_scaled_mm**. Three compounding fixes turned a 10.1 ms native-Triton FP8 GEMM into 1.25 ms (7.84x dev / 8.32x holdout vs native Triton; 3.15x vs rocBLAS FP32 reference):
  1. Load row-major `B[N, K]` natively along contiguous `K` as `[BN, BK]` and pass `tl.trans(b)` to `tl.dot` (loading `[BK, BN]` scalarizes 1-byte loads along stride `K`).
  2. Decode finite OCP E4M3FN bytes straight to scaled FP16 (`val / 256.0`) via `((u16 & 0x80) << 8) | ((u16 & 0x7F) << 7)` bitcast to `tl.float16` (preserving all finite subnormals down to `2^-17` without FP16 overflow at `448 / 256 = 1.75`), run native FP16 WMMA, and fold `256 * 256 = 65536.0` once per `group_k=128` block into `b_scale`.
  3. Shrink `BK` from 64 to **32** (`64x128x32` for `M >= 1024`, `64x64x32` for `M < 1024`) with `num_warps=4, num_stages=2, waves_per_eu=2`. Dropping `BK=64 -> 32` cut compiled spills from 1,376 to 86 and shared memory from 32 KiB to 2 KiB, speeding up `4096^3` by 2.19x (`11.6 ms -> 5.3 ms`).
- **fused_moe**. Build expert block tables entirely on GPU (`torch.sort` + 1-CTA binary-search prefix scan + per-expert fill) and launch GEMM1/GEMM2 with the host-free upper bound `cdiv(M * top_k, BM) + E` (early return when `pid_m >= *num_blocks`). Fuse Gate+Up projections and `exp2` SwiGLU inside GEMM1, storing the intermediate activation in **FP16** (not BF16) and running FP16 WMMA so FP32 outputs satisfy `atol=1e-4` corner checks (BF16 intermediate drifted `1.3e-4`). Applying the exact same **`BK=32, num_stages=2, waves_per_eu=2`** law cut GEMM1/GEMM2 spills from 288 to 0/3 and gained 1.26x dev / 1.39x holdout over `BK=64`. For tiny decode batches (`M <= 16`), bypass sorting with a direct `(M * top_k, cdiv(N, 16))` kernel using `BN=16, BK=128` and `.cg` weight loads (`M=1, E=128` dropped from `433 us -> 188 us`, 86x vs reference).
