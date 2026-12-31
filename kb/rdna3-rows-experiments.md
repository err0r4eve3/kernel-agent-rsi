---
id: rdna3-rows-experiments
title: RDNA3 wide row reductions and stable MoE alignment
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
stage: q2_refine
verified: 2026-12-28
sources: [docs/rdna3-flash-kernel-lessons.md]
tags: [rmsnorm, adaln, reduction, prefix, moe, ds_fused_add_rmsnorm_h7168, dit_adaln_softcap_gate_residual, moe_align_block_size]
derived_from: [ds_fused_add_rmsnorm_h7168, dit_adaln_softcap_gate_residual, moe_align_block_size]
summary: Measure padding against unrolling, test wide CTA reductions, and include exact output sizing in MoE latency.
boundary: "gfx1100 wave32. Recheck row width, layout, output mutation, and exact ordering before reuse."
---

# Reductions and alignment on gfx1100

- **ds_fused_add_rmsnorm_h7168**. Keep the masked 8192-wide single row, 32-wave CTA as a competitive control. Seven unmasked 1024-element vectors remove padding but extend live ranges: unlike NVIDIA L4 (`sm_89`), where `7x1024` unrolling wins across DeepSeek RMSNorm widths, the 16-wave unrolled candidate regressed on large streaming batches on `gfx1100`. Compare small and streaming rows separately. Count two BF16 input reads and one output write plus weights for this output-only contract.
- **dit_adaln_softcap_gate_residual**. Keep centered variance to avoid cancellation. Compare a static token stride, reciprocal square root and an exp2-based tanh against the original path. Check small and saturated gate values. At this width 16 waves beat 8 in screening. Attribute any gain to the bundle until ablated.
- **moe_align_block_size**. For stable expert ordering, count assignments per contiguous segment and expert, prefix across segments, then scatter with local ranks. Charge both intermediate tables and padding. Compare with a direct path for small token counts. An upper bound of assignments + experts × (alignment − 1) permits preallocation. Slicing to a GPU-computed length can still synchronize the host and retain the whole allocation.

## Traffic and batch size

For long streams of BF16 residual and hidden rows, try the Triton .cg load modifier on both inputs and leave the reused weight on the default path. At fixed width 7168, the modified path won for 539, 11949 and 14521 rows. Preserve the original path for small batches. The tested cutoff of 128 rows lies between measured groups and is not a measured crossover. Do not infer a cache hit rate from timing alone.
