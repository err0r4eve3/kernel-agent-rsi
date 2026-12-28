---
id: zoo-triton-fused-ops
title: Kernel Zoo — Topology-Indexed Triton Fusion Primitives (Norms, Gated Activations, Short-Window Conv, Top-K Routing)
backend: triton
card_type: technique-card
stage: q1_draft
bottleneck_tags: [MEM_BANDWIDTH_BOUND, LAUNCH_OVERHEAD_BOUND]
when_narrow: Fusing multi-op PyTorch eager chains (LayerNorm/RMSNorm/AdaLN + modulation/softcap + residual, gated activations, short-window causal conv, top-k + softmax, rotary projections)
summary: Topology-driven single-pass register fusion patterns without intermediate HBM round-trips, covering non-pow2 masked centering, 1D L2-gated streaming, boundary-only state loads, and monotonic pre-exp top-k.
tags: [triton, rmsnorm, layernorm, adaln, softcap, residual, silu, swiglu, conv1d, causal, initial_state, moe, topk, gating, softmax, expert_groups, rope, qkv, fusion]
status: measured
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not fuse epilogues or multi-stage reductions when extra shared buffers cut occupancy below memory saturation."
---

# Topology-Indexed Triton Fusion Primitives

- **Fused Normalization + Modulation + Nonlinearity + Residual (RMSNorm / LayerNorm / AdaLN / Softcap)**:
  - Compute mean and variance in `fp32` using `BLOCK = triton.next_power_of_2(D)` with explicit column mask `mask = cols < D`; for mean-subtracted LayerNorm on non-power-of-2 `D` (e.g. `2560`, `3072`), **zero out padded lanes before squaring** (`xc = tl.where(mask, x - mean, 0.0); var = tl.sum(xc * xc, axis=-1) / D`) so masked lanes never corrupt variance. Keep `num_warps <= 8` (`8..16` for `BLOCK >= 2048`) and use `.cg`/`.cs` streaming modifiers when appropriate.
  - When conditioning vectors (`shift, scale, gate` of shape `[B, 3*D]`) broadcast across `N` tokens per batch, tile `M = 2..4` rows per CTA with `eviction_policy="evict_last"` on conditioning loads and `evict_first` on streaming `[B, N, D]` activations/residuals. Express `softcap * tanh(y / softcap)` stably in `fp32` via `softcap * (2.0 * tl.sigmoid(2.0 * y * inv_softcap) - 1.0)` or overflow-safe `exp2(-2.0 * abs(z) * LOG2E)`.
- **Bandwidth-Bound Gated Elementwise Projections (SwiGLU / GeGLU / Gated Residual)**:
  - Flatten aligned `(rows, split)` into a **1D row-major single-row tile grid** `rows * (split // BLOCK)` (avoiding HIP `grid_y > 65535` limits and preserving single-row DRAM page locality). Gate `eviction_policy="evict_first"` strictly above the device L2/Infinity Cache capacity (`per-tensor >32 MiB` / `~54–96 MiB` R+W working set on the 7900 XTX's `96 MiB` Infinity Cache + `6 MiB` L2, `~40 MiB` empirical threshold on the L4's `48 MiB` L2), keep gated products in `fp32` registers, and cast once at final `tl.store`.
- **Short-Window Depthwise / Causal Convolutions (`W <= 8` with `initial_state`)**:
  - Read `initial_state` only when `pid_l == 0` (interior tiles read only `x`); avoid full-tensor `.to()`/`.contiguous()` pre-copies. Unroll the small kernel window via `tl.static_range(W)` over 2D `(BLOCK_C, BLOCK_T)` tiles and fuse bias + activation in registers.
- **Monotonic Top-K + Softmax Routing (Flat & Grouped `expert_groups`)**:
  - Fuse **both** non-grouped and grouped routing (`num_expert_groups > 0`, `topk_group > 0`) inside `@triton.jit` (never fall back to PyTorch eager on corner kwargs). **Always select group-max and top-k on raw pre-`exp` `fp32` logits** with deterministic lowest-index tie-breaking (post-`exp` selection suffers 1-ULP tie collapse and index flips). Merge `k=0` argmax with `row_max` (`w_0 = inv_sum`), compute `exp2((val - row_max) * LOG2E) * inv_sum` only for the `K` winners, and keep `1D (num_warps=1)` single-wave reduction for `E <= 256` (using native `tl.max(..., return_indices=True)` on NVIDIA `sm_80+` PTX vs packed 64-bit `tl.max` on AMD RDNA3 `gfx1100`).
- **Multi-Head Position / Projection Micro-Kernels (RoPE / QKV Split)**:
  - Launch a flat 1D head grid `(n_tokens * total_heads,)` (or return an untouched pass-through slice view when `T=1` no-bias reference returns an input view) with zero write races, precompute frequency/shape constants in `__init__`, and fold input strides directly into pointer arithmetic (`num_warps=1` or `2`).
