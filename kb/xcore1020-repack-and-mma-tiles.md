---
id: karsi::maca.xcore1020.inplace-repack-and-mma-tiles
title: N260 Weight Loads — Read Roofline, In-Place Repack, 64x16 MMA Tiles
backend: maca
tags: [maca, xcore1020, n260, q8_0, mxfp4, repack, gemv, mmvq, matrix-core, roofline, bandwidth]
card_type: technique-card
status: measured_single
verified: 2026-12-31
arch: [xcore1020, n260]
when_guard: "backend == 'maca'"
wave_mode: wave64
summary: Compare read-bound kernels with 1426 GB/s; repack Q8_0 and MXFP4 weights in place into aligned rows; use 64x16 INT8 MMA tiles for 5..16 columns.
when_narrow: Quantized GEMV/GEMM on xcore1020 whose time goes to loading Q8_0 or MXFP4 weights
boundary: "One N260 with MACA 3.10.1.11. The byte layouts apply to 34-byte Q8_0 and 17-byte MXFP4 blocks."
---

# N260 weight loads: read roofline, in-place repack, MMA tile width

- **Judge read-dominated kernels against the pure-read roofline, 1426 GB/s**, not the 1354 GB/s copy bandwidth. A Q8_0 LM-head GEMV reached 1295 GB/s after the repack below (91% of the roofline); the interleaved layout took 1263 us for the same work instead of 661 us.
- **Q8_0 and MXFP4 blocks have odd strides (34 B, 17 B), so vector loads fall back to narrow ones.** Repack the weights in place, once, when they are loaded:
  - Q8_0 row of `nb` blocks -> `[lo16B x nb][hi16B x nb][fp16_d x nb]`: every load is an aligned 16-byte vector. 329 tensors took 11.9 ms.
  - MXFP4 -> interleaved tiles of 16 rows. 56 MoE tensors took 292 ms.
  - The size stays the same (0 MiB more), because the rows are rearranged through LDS.
- **In-place repack changes what every other reader sees.** Keep an interval map from address to layout, so that views into the middle of a tensor resolve, and restore the original layout before a partial write.
- **Tile width of the INT8 Matrix Core GEMM follows the number of columns `n`:**
  - `n = 1..4`: a streaming decode kernel with low register use; no Matrix Core.
  - `n = 5..16`: 64x16 tiles, where all 4 waves do useful work. A 32x32 tile wastes half of the waves and lost 1.89% on a 6-token prefill; the 64x16 and 64x32 tiles turned that into a gain of 6.64%.
  - `n = 17..32`: 64x32. `n = 33..64`: 64x64.
- xcore1020 has `__builtin_mxc_mma_16x16x16i8` (255 TOPS, 1.91x the FP16 rate) and no `16x16x32i8`.
- Rejected on the same card: MXFP4 decode with one wave and no LDS (-17.4%), because 64 threads convert the same activations again and again.
