---
id: lds-residency-and-output-reuse
title: Hardware Pattern — LDS Residency Redline, R-Way Output Reuse & Grid Fast Axis
backend: generic
tags: [lds, smem, residency, occupancy, output-reuse, l2-swizzle, grid-axis, fusion, maca, flash_mla]
card_type: technique-card
status: measured_single
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not add R-way buffering when per-CTA register count exceeds occupancy cliff or spills to local memory."
---

# LDS Residency Redline, R-Way Output Reuse & Grid Fast Axis

Representative 64-lane CU guidance (always inject real hardware limits via `--arch-spec`):

- **LDS residency redline**: On a typical 64 KiB/CU shared-memory budget, letting one CTA allocate 64 KiB cuts residency from 2 CTAs to 1 CTA and can cost 20%+ end-to-end latency. Halving per-CTA LDS (e.g. shrinking `BLOCK_K` or reusing one staging buffer so LDS <= 32 KiB) to restore 2-CTA residency is often the largest single-step gain.
- **R-way output reuse on one staging buffer**: When single-tile geometry hits the LDS budget ceiling, assign `R` output tiles sharing the same `A`/`Q` tile to one CTA and reuse a single `B`/`KV` shared-memory staging buffer sequentially inside the K loop. `R=2` leaves LDS unchanged (preserving 2-CTA residency) while cutting requested tile bytes per output tile by ~25% (`32 KiB -> 24 KiB`). Watch the register ceiling: `R=4` frequently spills past 256 regs/thread and collapses performance.
- **Diagnose failed fusions via buffer count**: When a fused kernel (e.g. Gate/Up or RoPE+KV+Attention) runs slower than unfused, check whether it allocated an extra shared-memory buffer that destroyed CTA residency before discarding the fusion idea.
- **Align the grid fast axis with L2 reuse**: Map the dimension whose CTAs share the same input tile (same `A` row block or same KV page) onto `blockIdx.x` (the fast launch axis) so concurrent CTAs share through L2 instead of launching with zero L2 overlap.
