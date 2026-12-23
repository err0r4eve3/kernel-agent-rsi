---
id: zoo-triton-fused-ops
title: Kernel Zoo — Triton Fused Memory-Bound Ops (RMSNorm, SwiGLU, Conv1d, MoE, RoPE)
backend: triton
tags: [triton, rmsnorm, rms_norm, residual, silu, swiglu, silu_and_mul, conv1d, causal, initial_state, moe, topk, gating, softmax, expert_groups, rope, qkv, fusion]
---
# Triton Fused Ops Patterns

- **fused_add_rms_norm**: Fuse `x + residual` write and FP32 variance RMSNorm in one pass; cast intermediate `s = (x + r).to(dtype)` before squaring when matching BF16 reference. Keep `num_warps <= 8` with tiled loop for `hidden_size > 4096`; use `.cg`/`.cs` cache modifiers.
- **silu_and_mul / SwiGLU**: Flatten `(rows, split)` into a **1D grid** `cdiv(rows*split, BLOCK)` (not 1-CTA-per-row loops) so large splits fill all CUs; compute in FP32 with `tl.sigmoid`.
- **causal_conv1d**: Read `initial_state` only when `pid_l == 0` (interior tiles read only `x`); avoid full-tensor `.to()`/`.contiguous()` copies. Use 2D `(BLOCK_C, BLOCK_T)` tiles with `tl.static_range(W)` and fuse bias + SiLU.
- **moe_topk_gating_softmax**: Fuse **both** non-grouped and grouped routing (`num_expert_groups > 0`, `topk_group > 0`) inside one `@triton.jit` kernel. Use `tl.max(scores, axis=0, return_indices=True)` and accumulate top-k into a `BLOCK_K` register vector with a single vectorized `tl.store`.
- **fused_qkv_rope**: Launch a flat 1D grid `(n_tokens * (H + 2*KV_H),)` so every Q/K/V head runs independently with zero write races. Precompute `LOG_BASE: tl.constexpr`, use `num_warps=1` or `2`.
