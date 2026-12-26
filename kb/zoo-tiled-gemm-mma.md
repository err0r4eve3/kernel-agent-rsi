---
id: zoo-tiled-gemm-mma
title: Kernel Zoo — Tiled GEMM, Block-Scale Soft-FP8 & Multi-Regime Dispatch
backend: generic
tags: [gemm, matmul, mma, tensor-core, wmma, fp8, soft-fp8, block-scale, tiling, epilogue, cutlass, triton]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not pick oversized MMA tiles when M/N dimensions are tiny and wave quantization dominates latency."
---

# Kernel Zoo: Tiled GEMM & Block-Scale Soft-FP8

Key design axes to decouple (structure vs autotune):
- **Structure**: L2 swizzled CTA ordering (`GROUP_SIZE_M = 8` grouped M/N blocks), split-K for small-M / huge-K regimes, and fused epilogue in registers before global store.
- **128x128 Block-Scale Soft-FP8 (`E4M3FN` `uint8` + `float32` `w_scale`)**:
  1. **Delayed 128-K accumulator scaling**: when `w_scale` has `128x128` block granularity and `BLOCK_N` divides `128` (e.g. `BLOCK_N=128`, `BLOCK_K=32` or `64`), accumulate `sub_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)` across the `128 // BLOCK_K` inner `tl.dot(x, tl.trans(w_bf16), sub_acc)` steps WITHOUT scaling `x` on every `BLOCK_K` step, then fold `acc += sub_acc * s` ONCE per `128` K-elements (4x fewer VALU conversions and zero BF16 pre-scaling rounding loss).
  2. **Triton `uint16 -> bfloat16` bitcast type safety**: always construct 16-bit mask/bias constants explicitly via `tl.full((), 0x3C80, dtype=tl.uint16)` (or cast `(expr).to(tl.uint16)`) immediately before `.to(tl.bfloat16, bitcast=True)` — bare Python int literals promote expressions to `int32` and fail Triton's bitwidth check on 16-bit bitcast.
  3. **Shape-regime tile dispatch (deep-K vs large-M/shallow-K)**: no single tile fits all GEMM aspect ratios! Dispatch tile sizes by `(M, N, K)` in `forward`:
     - Standard / deep-K (`K >= 2048`, `M <= 1024`): `BLOCK_M=64, BLOCK_N=128, BLOCK_K=32` (or `64`), `num_warps=8, num_stages=2`.
     - Large-M / shallow-K (`M >= 2048` or `K <= 1024`, e.g. `3072 x 6144 x 512`): `BLOCK_M=128` (or `256`), `BLOCK_N=128`, `BLOCK_K=64`, `num_warps=8, num_stages=2` (halves global `w_u8` reload traffic across `M`; avoid `num_stages=1` on RDNA3 `gfx1100`, which disables pipelining and spikes VGPRs >200).
- **Autotune params**: `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `NUM_WARPS`, `NUM_STAGES`, `GROUP_SIZE_M`.
- Verify both numeric accuracy (subnormal + normal E4M3FN values + non-128-aligned `N` tails like `N=2624`) and physical `roofline_check` utilization.
