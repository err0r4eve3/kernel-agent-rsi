---
id: zoo-triton-fused-ops
title: Kernel Zoo — Triton Fused Memory-Bound Ops (RMSNorm, SwiGLU, Conv1d, MoE, RoPE)
backend: triton
tags: [triton, rmsnorm, rms_norm, residual, silu, swiglu, silu_and_mul, conv1d, causal, initial_state, moe, topk, gating, softmax, expert_groups, rope, qkv, fusion]
---
# Triton Fused Ops Patterns

- **fused_add_rms_norm**: Fuse `x + residual` write and FP32 variance RMSNorm in one pass; cast intermediate `s = (x + r).to(dtype)` before squaring when matching BF16 reference. Keep `num_warps <= 8` with tiled loop for `hidden_size > 4096`; use `.cg`/`.cs` cache modifiers.
- **silu_and_mul / SwiGLU**: Flatten `(rows, split)` into a **1D row-major single-row tile grid** `rows * (split // BLOCK)` when aligned (or `cdiv(rows*split, BLOCK)` fallback), streaming with `eviction_policy="evict_first"` once working set exceeds L2/Infinity Cache (`~54 MiB` on 7900 XTX, `~40 MiB` on L4); match BF16 reference rounding `act = (gf * tl.sigmoid(gf)).to(dtype); out = (act.to(tl.float32) * up.to(tl.float32)).to(dtype)` (`0.000` max diff).
- **causal_conv1d**: Read `initial_state` only when `pid_l == 0` (interior tiles read only `x`); avoid full-tensor `.to()`/`.contiguous()` copies. Use 2D `(BLOCK_C, BLOCK_T)` tiles with `tl.static_range(W)` and fuse bias + SiLU.
- **moe_topk_gating_softmax**: Fuse **both** non-grouped and grouped routing (`num_expert_groups > 0`, `topk_group > 0`) inside `@triton.jit`. **Always select group-max and top-k on raw pre-`exp` `fp32` logits** (NEVER on post-`exp` `probs/scores`, where `tl.exp` 1-ULP rounding collapses near-ties and causes fresh-seed `NOT_CONFIRMED` index flips). Merge `k=0` argmax with `row_max` (`w_0 = inv_sum`, saving 1 full reduction and 1 `exp2`), compute `exp2((val - row_max) * LOG2E) * inv_sum` only for the `K` winners, and keep `1D (num_warps=1)` single-wave reduction for `E <= 256` to avoid cross-warp LDS barriers.
- **mla_decode_attention**: Cover full `D_NOPE` (e.g. `512`) in a single CTA to load `c_kv` once for both $QK^T$ and $PV$, gating Split-KV by `batch * grid_h` SM occupancy. For variable-length `seq_lens: [B]` without `cu_seqlens`, compute `kv_base` via a single masked vector load + `tl.sum` (`b_offs = tl.arange(0, BLOCK_B)`) instead of a serial `for j in range(pid_b): tl.load(SeqLens_ptr + j)` loop.
- **fused_qkv_rope**: Launch a flat 1D grid `(n_tokens * (H + 2*KV_H),)` (or `(H + KV_H,)` for `T=1` no-bias decode returning zero-copy `V` slice view) so every head runs independently with zero write races. Precompute `LOG_BASE: tl.constexpr` and shape tuples in `__init__`, using `num_warps=1` or `2`.
