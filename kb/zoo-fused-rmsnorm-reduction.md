---
id: zoo-fused-rmsnorm-reduction
title: Kernel Zoo — Fused RMSNorm / Warp Reduction
backend: generic
tags: [rmsnorm, layernorm, reduction, warp-shuffle, fusion]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not use single-CTA row reductions when hidden dimension exceeds register/shared capacity and forces spills."
---

# Kernel Zoo: Fused RMSNorm / Reduction

- Cache input row in registers (when hidden dim fits) or L1/shared memory to perform a single global read and single global write.
- Use butterfly warp shuffle reductions (`__shfl_xor_sync`) within each warp; use shared memory only once across warps per CTA.
- Accumulate variance in FP32 even when inputs/outputs are FP16 or BF16.
- Validate on odd hidden dimensions, extreme magnitudes, and all-zero rows.
