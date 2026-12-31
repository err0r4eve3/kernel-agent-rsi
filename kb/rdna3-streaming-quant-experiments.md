---
id: rdna3-streaming-quant-experiments
title: RDNA3 streaming elementwise, multi-row RMSNorm, and SW E4M3FNUZ quantization
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/rdna3-common-ops-lessons.md]
stage: q2_refine
tags: [rmsnorm, swiglu, silu, fp8, quant, kvcache, streaming, rms_norm, silu_and_mul, per_token_group_quant_fp8, reshape_and_cache]
derived_from: [rms_norm, silu_and_mul, per_token_group_quant_fp8, reshape_and_cache]
summary: Use non-persistent flat grids, exact-divisor blocks, multi-row CTAs for narrow rows, .cg on non-reused streams (tensor >32 MiB / R+W working set >54–96 MiB on 96 MiB IC), and branchless FP32->E4M3FNUZ bit-packing.
boundary: "RX 7900 XTX (gfx1100, ROCm 7.2, Triton 3.5.1). Verify FP8 format (E4M3FNUZ vs E4M3FN) and non-negative slot contracts before reuse."
---

# Streaming memory-bound kernels on gfx1100

- **rms_norm**. Pack multiple narrow rows per CTA (`ROWS=16, num_warps=4` at H=128; `ROWS=2, num_warps=8` at 1024 < H <= 1536) to amortize block scheduling and hide masked padding, while keeping `ROWS=1` at H >= 2048 so VGPRs stay low (21 regs, 0 spills at H=7168). Non-persistent grids with `.cg` load and store above 32 MiB beat persistent `while`-loop CTAs across every large batch (persistent regressed 13% on dev shapes because loop-carried weights reduce dynamic CU load balancing). Keep single-pass loads; two-pass chunking doubles HBM traffic and regresses wide rows.
- **silu_and_mul**. Replace per-row inner loops with a 1D flat grid `(M * tiles_per_row,)` and pick `BLOCK` as the largest power-of-two divisor of `split` (1024, 512, or 256) to remove masked tail lanes on `split = 768, 1536, 2560`. Pair `g / (1.0 + tl.math.exp2(-g * 1.44269504))` with `.cg` loads and stores above 32 MiB (~88% of 960 GB/s HBM ceiling). Persistent grids also regressed here (~7% slower than non-persistent).
- **per_token_group_quant_fp8**. On gfx1100 (no native FP8 conversion instructions), native Triton `.to(tl.float8e4b8)` lowers to bulky software emulation that bottlenecks L3-resident and medium streaming shapes. Replace it with a branchless IEEE-754 FP32-to-E4M3FNUZ RNE bit-packer (34 regs, 0 spills): align subnormals (`ab < 0x3C000000`) via `(abs_f + 8192.0).to(uint32, bitcast=True) - 0x46000000`, round normals via `((ab - (119 << 23)) + 0x7FFFF + lsb) >> 20`, and clear the sign bit when magnitude is zero (since `0x80` is NaN in E4M3FNUZ). Combine with 8 groups per CTA (`num_warps=4`), `int64` group offsets (essential when `M * H > 2^31`), and `.cg` loads/stores above 32 MiB.
- **reshape_and_cache**. Eliminate host-device syncs from boolean `slot_mapping[valid]` indexing by checking `slot < 0` inside the scatter kernel. Fuse the K and V cache clones into one kernel and view same-dtype 16-bit tensors as `int32` (2x BF16) to widen coalesced transactions.
