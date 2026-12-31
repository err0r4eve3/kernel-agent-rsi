---
id: rdna3-conv-rope-routing-experiments
title: RDNA3 causal Conv1D stencil caching, uniform QKV-RoPE, and register Top-K
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/rdna3-common-ops-lessons.md]
stage: q2_refine
tags: [conv1d, rope, moe-gate, topk, routing, causal_conv1d, fused_qkv_rope, moe_topk_gating_softmax, topk_filter]
derived_from: [causal_conv1d, fused_qkv_rope, moe_topk_gating_softmax, topk_filter]
summary: Keep L1 caching on overlapping stencil reads, balance Q/K/V RoPE CTAs, pack uint64 (val, ~idx) for single-reduce MoE Top-K, and use bounded for-loop binary search.
boundary: "gfx1100 wave32 (Triton 3.5.1 ROCm 7.2). Recheck grouped routing power-of-two constraints and tie-breaking semantics."
---

# Stencil, RoPE, and Top-K selection laws on gfx1100

- **causal_conv1d**. Split `L == 1` decode from `L > 1` prefill: at `L == 1`, `x[C, 1]` is contiguous across channels, so a `BLOCK_C=128` kernel coalesces across channels instead of launching `C` single-element blocks. On prefill (`L > 1`), branch once on `pid_l > 0` so interior tiles skip all initial-state conditionals, and **never apply `.cg` to the `W=4` shifted input loads**—bypassing L1 on overlapping stencil taps caused a 1.20x regression on `8192 x 14807`. Keep default L1-cached reads and apply `.cg` only to non-reused output stores exceeding `32 MiB` per tensor (`>54–96 MiB` total R+W working set on the `96 MiB` Infinity Cache).
- **fused_qkv_rope**. Launch a uniform `(T, num_q_heads + 2 * num_kv_heads)` grid instead of `(T, num_q_heads)` so K and V work does not create a 3x tail on the first `num_kv_heads` CTAs. Load `(x1, x2)` half-pairs directly to avoid gather/select overhead and halve trig ops. Keeping a small cached 256-byte `inv_freq` tensor in L1 with `num_warps=2` beat recomputing `exp2` inline with `num_warps=1` (22.6 vs 24.4 us).
- **moe_topk_gating_softmax**. For non-negative softmax probabilities (`E <= 256`), pack `(scores_u32 << 16) | (65535 - idx)` into `uint64` so a single `tl.max` reduction returns both the winning value and exact smallest-index tie-breaker, beating two-reduction `tl.max + tl.argmax` by 1.18x overall (1.36x at `E=256`). Pack `ROWS=4, num_warps=4` to lift CU wave occupancy past RDNA3's 16-workgroup-per-CU cap for `num_warps=1`. Implement grouped routing (`num_expert_groups > 0`) inside Triton to avoid eager fallback.
- **topk_filter**. Map FP32 logits (canonicalizing `-0.0 -> +0.0`) via order-preserving `uint32` bijection and run a single-pass binary search for `H <= 8192` (54 regs, 0 spills, ~82% HBM ceiling at `15381 x 4096`). Use a bounded `for _ in range(32): if lo < hi:` loop rather than `while lo < hi:`—on Triton 3.5.1 ROCm, `while` inflated register usage from 136 to 216 VGPRs and slowed `H=4096` by 1.36x. Also avoid packing three 16-bit counters into `int64` for 4-way search (1.28x slower than 1-bit `int32` sum reductions on gfx1100). For huge vocabularies (`H > 8192`, e.g. 152K), a 3-stage block-threshold filter (`BLOCK1=2048`) removes `torch.topk` completely.
