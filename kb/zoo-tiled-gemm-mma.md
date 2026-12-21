---
id: zoo-tiled-gemm-mma
title: Kernel Zoo — Tiled GEMM with Tensor Core / MMA Epilogue Fusion
backend: generic
tags: [gemm, matmul, mma, tensor-core, tiling, epilogue, cutlass, triton]
---
# Kernel Zoo: Tiled GEMM

Key design axes to decouple (structure vs autotune):
- **Structure**: L2 swizzled CTA ordering (grouped M/N blocks), split-K for small M/N regimes, fused bias/activation epilogue in registers before global store.
- **Autotune params**: `BLOCK_M`, `BLOCK_N`, `BLOCK_K`, `NUM_WARPS`, `NUM_STAGES`, `GROUP_SIZE_M`.
- Verify both numeric accuracy (high-variance inputs + non-power-of-2 shapes) and physical `roofline_check` utilization.
