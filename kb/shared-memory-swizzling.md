---
id: shared-memory-swizzling
title: Shared Memory Bank-Conflict Elimination via XOR Swizzling
backend: generic
tags: [smem, shared-memory, bank-conflict, swizzle, tile, gemm]
---
# Shared Memory Swizzling

When shared-memory tiles show stride-power-of-two bank conflicts:
- Classic fix: pad row stride by +1 or +4 elements (simple, costs extra smem).
- Zero-waste fix: XOR swizzle column index using upper row bits: `swz_col = col ^ (row & mask)` for aligned vector chunks.
- Recheck occupancy after padding because increased shared memory per CTA can drop `shared_mem_limit_ctas`.
