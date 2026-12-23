---
id: triton-rocm-rdna3-tuning
title: Triton GPU Tuning — ROCm RDNA3 (gfx1100) & Generic Launch Discipline
backend: triton
tags: [triton, rocm, rdna3, gfx1100, wave32, num_warps, cache_modifier, launch, fusion]
---
# Triton ROCm RDNA3 (gfx1100) & Launch Tuning

- Keep `num_warps <= 8` (prefer `1, 2, 4, 8`): on WSL2 ROCm `gfx1100`, `num_warps=16` risks cross-warp barrier overhead and intermittent `SIGSEGV` at large `BLOCK_N`. Use a loop tile instead of giant single-shot blocks.
- Use `cache_modifier=".cg"` on read-once streaming loads and `cache_modifier=".cs"` on write-once outputs for bandwidth-bound kernels; prefer `tl.exp2(x * 1.4426950408889634)` over `tl.exp(x)`.
- Eliminate extra host/GPU copies in `forward`: avoid unnecessary `.to(dtype)`, `.contiguous()`, `torch.cumsum`, or `torch.cat` before launching `@triton.jit`.
- Dispatch `(BLOCK, num_warps)` by tensor shape (small/launch-bound vs large/bandwidth-bound) and flatten grids so small rows saturate all 96 CUs.
- For low-variance timing on ROCm, reuse a single non-blocking stream (avoid idle extra streams or background waiting events that inflate `hipEventRecord`/small-kernel latency), and run a same-input `torch.equal` determinism check to catch silent >64 KB LDS out-of-bounds reads on ROCm 6.x.
- On CDNA (e.g., MI300X), calibrate cold-flush buffer size to the locally probed Infinity Cache/MALL capacity and tune `waves_per_eu` / `GROUP_SIZE_M` via `--arch-spec` rather than copying CUDA defaults.
