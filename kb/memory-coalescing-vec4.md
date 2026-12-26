---
id: memory-coalescing-vec4
title: Coalesced Vectorized Global Loads (vec4 / 128-bit)
backend: generic
tags: [memory, bandwidth, coalescing, vec4, float4, dram]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not force 128-bit vector loads when tensor strides are non-contiguous or inner dimensions are unaligned."
---

# Coalesced Vectorized Global Loads

When `bottleneck == memory_bandwidth` and DRAM efficiency lags peak bandwidth:
- Ensure consecutive threads in a warp access contiguous addresses (stride-1 coalescing).
- Upgrade scalar 32-bit loads (`float`) to 128-bit aligned vectorized loads (`float4` / `uint4` / `tl.load` contiguous tiles) when row alignment is a multiple of 16 bytes.
- Guard tail elements cleanly so unaligned shapes never silently read out of bounds.
- Verify with `compute-sanitizer memcheck` and `byte_floor_check` after changing load widths.
