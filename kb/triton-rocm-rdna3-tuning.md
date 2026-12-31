---
id: triton-rocm-rdna3-tuning
title: Triton GPU Tuning — ROCm RDNA3 (gfx1100) Wave32 & Memory Hierarchy Laws
backend: triton
arch: [gfx1100, rdna3]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
stage: q1_draft
bottleneck_tags: [MEM_BANDWIDTH_BOUND, LAUNCH_OVERHEAD_BOUND, REGISTER_OR_SRAM_SPILL]
when_narrow: Writing or tuning Triton kernels on AMD RDNA3 gfx1100 (96 CUs / 48 WGPs, wave32, 96 MiB Infinity Cache + 6 MiB L2)
summary: RDNA3 wave32 warp sizing, Infinity Cache eviction threshold (per-tensor >32 MiB / working set >54–96 MiB on the 96 MiB cache + 6 MiB L2), HIP grid_y<=65535 1D flattening, grid-adaptive num_warps, single-wave short-row reduction, and constexpr global discipline.
tags: [triton, rocm, rdna3, gfx1100, wave32, num_warps, cache_modifier, launch, fusion, inline_asm, sfu, reduction, elementwise]
status: measured
verified: 2026-12-26
boundary: "Do not apply RDNA3 wave32 knobs or ISA intrinsics to CDNA wave64, CUDA, or MACA backends."
---

# Triton ROCm RDNA3 (gfx1100) Hardware & Launch Laws

- **Warp & block sizing (`wave32`)**: use `num_warps` in `1, 2, 4, 8` for general masked tiled loops on WSL2/ROCm `gfx1100`. For single-shot wide row reductions (`BLOCK >= 2048`, e.g. LayerNorm / RMSNorm / AdaLN across `D = 2048..4096`), `num_warps = 8` or `16` with `M = 2` rows/CTA (reusing per-batch broadcast vectors via `eviction_policy="evict_last"`) maximizes memory-level parallelism without LDS bank conflicts.
- **Module-scope constants in Triton**: every module-level scalar referenced inside `@triton.jit` MUST be wrapped as `LOG2E = tl.constexpr(1.4426950408889634)` (plain `_LOG2E = 1.4426...` raises `NameError`, and type-annotated `LOG2E: tl.constexpr = ...` is rejected by Triton's AST parser).
- **HIP `gridDim.y / gridDim.z <= 65535` hard limit & 1D row-major locality**: large row counts (`M > 65535`) crash HIP with `invalid argument` if placed on `program_id(1)`/`grid[1]`. Always use a **1D row-major flat grid** `(M * cdiv(H, BLOCK_N),)` or place the large dynamic row axis on `program_id(0)` (`grid_x`, limit `2^31 - 1`), cast pointer strides to `tl.int64`, and avoid software `while row < M` persistent loops (`20%–35%` slower on `gfx1100` for streaming elementwise ops).
- **Infinity Cache threshold (`per-tensor >32 MiB` / total read+write working set `>54–96 MiB`; physical cache is `6 MiB L2 + 96 MiB Infinity Cache`)**: On RX 7900 XTX microbench, warm read BW holds `1,466–1,603 GB/s` through `96 MiB` (`1,571 GB/s`) and drops to `832 GB/s` at `112 MiB`. Keep default caching below `54 MiB` working set (or on overlapping stencil reads such as `causal_conv1d`, where read-side `.cg` regressed `1.20x`). For non-reused streaming tensors exceeding `32 MiB` per tensor (`>54–96 MiB` total R+W), apply `eviction_policy="evict_first"` or `.cg`/`.cs` while keeping broadcast conditioning/weight vectors `evict_last`. Keep chained fused products/activations in `fp32` registers and cast to `out_ptr.dtype.element_ty` ONCE at final `tl.store`.
- **Short-row reductions (`N <= 256`) — single-wave zero-LDS rule**: keep `1D (1 row/CTA, num_warps=1)` so the entire reduction executes inside a single `wave32` via DPP/swizzle (`0 B` LDS, `0` `s_barrier`). Never pair `2D [BLOCK_M, N]` with `num_warps > 1` expecting 1 wave per row — Triton `BlockedEncoding` splits warps along inner `axis=1`, doubling AMDGCN instructions and injecting LDS barriers (`-36%` latency). On `gfx1100` `1D num_warps=1`, packed 64-bit `((ordered_u32.to(tl.uint64) << 32) | (0xFFFFFFFF - idx.to(tl.uint64)))` with `tl.max(packed, axis=0)` extracts max value and lowest-index tie-break in one pass (`~6%` faster than `return_indices=True`).
- **Pass-through slice zero-copy views (`launch_bound` micro-ops)**: when an operator returns multiple tensors and the reference semantics leave one output slice arithmetically untouched under certain flags (e.g. an unprojected pass-through tensor slice when optional bias is `None`), return a zero-copy `.view(...)` of that untouched slice only when the reference itself permits view aliasing, and precompute static shape tuples in `__init__`.
- **RDNA3 single-cycle VALU SFU scope boundary (`v_exp_f32` / `v_cos_f32` / `v_sin_f32`)**: AMDGCN `v_cos_f32`/`v_sin_f32` take **turns in `[0, 1)`** (`radians / (2 * pi) - floor(...)`), NOT radians. *Cost/benefit veto*: native inline-asm SFU only helps latency/VALU-bound `M=1` micro-kernels; on DRAM-bandwidth-bound kernels, `tl.sigmoid` / `tl.exp2(x * LOG2E)` matches inline asm within `<0.1%` because math is hidden behind memory traffic — prefer portable `tl.exp2` / `tl.sigmoid` first.
