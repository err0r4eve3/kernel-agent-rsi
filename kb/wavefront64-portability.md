---
id: wavefront64-portability
title: Hardware Constraint — 64-Lane Wavefront Portability (MACA / ROCm)
backend: generic
tags: [warp64, wavefront, maca, rocm, shuffle, mask, barrier, kp11, kp12, kp13]
card_type: technique-card
status: measured
verified: 2026-12-26
arch: [maca, c600, gfx942]
when_guard: "wave_width == 64"
wave_mode: wave64
boundary: "Do not force 64-bit ballot masks on Wave32-only CUDA kernels that rely on 32-bit lane indices."
---

# 64-Lane Wavefront Portability Checklist

- **Never hardcode 32-lane masks**: Avoid `0xffffffff`, `__ballot_sync(0xffffffff, ...)`, `lane >> 5`, `lane & 31`, and `warpSize == 32`. Use `uint64_t` masks, `__activemask()`, and runtime/template `warpSize` (checked by `KP11`).
- **Full-width warp reductions**: When calling `__shfl_xor` / `__shfl_down` with offset `16`, always include offset `32` or loop `for (int off = warpSize >> 1; off > 0; off >>= 1)` so lanes 32–63 participate (checked by `KP12`).
- **Divergent barriers**: Never place `__syncthreads()` inside a `threadIdx`/`lane` conditional block (checked by `KP13`).
- **Occupancy & register granularity**: Re-check `resident_threads_per_cu` and compiler VGPR/SGPR/AGPR/spill diffs (`diag resource-diff`) after changing block size or warp count.
