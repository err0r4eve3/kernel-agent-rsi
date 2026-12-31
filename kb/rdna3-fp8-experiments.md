---
id: rdna3-fp8-experiments
title: RDNA3 E4M3FN software decode for block-scaled GEMM
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured
stage: q2_refine
verified: 2026-12-28
sources: [docs/rdna3-flash-kernel-lessons.md]
tags: [fp8, e4m3fn, gemm, prefill, glm53_prefill_dense]
derived_from: [glm53_prefill_dense]
summary: Map E4M3FN bytes through FP16 with exact exceptional values, then preserve block scaling and BF16 rounding order.
boundary: "OCP E4M3FN only. Requires FP16 subnormal preservation. Revalidate all 256 codes on each toolchain."
---

# Software FP8 decode for glm53_prefill_dense

1. Widen bytes before shifting. Move the sign bit left by 8 and the lower seven bits left by 7. Combine and bitcast to FP16. For magnitude 127 explicitly select a NaN encoding. Both signed zeros must survive.
2. Convert to FP32 and multiply by 256 for the exponent bias difference. Check the smallest positive code maps to 2^-9. This mapping fails for FNUZ or flushed FP16 subnormals.
3. Apply the FP32 block scale before rounding the weight to BF16. Accumulate products in FP32. Folding 256 into the scale can overflow before multiplication. A tile using one scale must stay inside its scale block on both axes.
4. Verify all 256 byte values against the framework, including zero sign bits and NaNs. Check ragged output widths and nonuniform scale blocks separately. Compare K tiles of 32 and 64 at fixed warps and stages. On the tested gfx1100 shapes, smaller K tiles sometimes increased latency.

On the seven tested shapes, both directions improved on the two largest weight matrices. The whole-set result reversed across run orders. Treat the 96 MiB dispatch boundary as a development-set choice. Measure both paths at nearby sizes and do not credit noise on unchanged shapes. A legacy finite-only fallback requires a finite-input guarantee even when the new path passes all codes.
