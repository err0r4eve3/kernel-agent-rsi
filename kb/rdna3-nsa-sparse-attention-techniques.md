---
id: rdna3-nsa-sparse-attention-techniques
title: Fine-grained NSA block-sparse attention primitives and anti-patterns on gfx1100
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/campaign-lessons-flash-c600.md]
stage: q2_refine
tags: [nsa, sparse_attention, gqa, branchless_clamp, redmax, softmax, pair_coalesce, error_certificate, dsa]
derived_from: [native_sparse_attention, nsa_selection_attention]
summary: Combine wave-uniform block skipping with unmasked clamped tail loads, apply max-free exp2 softmax only on bounded single-panel logits, coalesce adjacent GQA token pairs only under high block overlap, and avoid two-stage uniform-window certificates when causal prefix CTAs share the same launch.
boundary: "gfx1100 wave32 (ROCm 7.2, Triton 3.5.1). Max-free softmax overflows FP32 when scaled logit exceeds 88 (log2e*logit >= 128); pair coalescing regresses on random non-overlapping indices."
---

# Fine-grained block-sparse attention primitives on gfx1100

All four patterns below were migrated from C500 Native Sparse Attention (NSA) competition kernels and re-verified on RX 7900 XTX (`gfx1100`, 128 MiB Infinity Cache cold flush + 200 ms GPU preload, paired two-direction ABBA, 7 samples/leg):

1. **Wave-uniform whole-block skip + unmasked clamped tail load (`1.049x`, vs `0.595x` naive branchless clamp)**.
   - *Rule*: Separate wave-uniform block validity from lane-divergent intra-block masking. When an entire sparse block is sentinel (`blk < 0` or `blk >= num_blks`) or strictly future (`blk * BS > t_pos`), every lane in a 1-token GQA CTA evaluates the exact same condition: skip it with a scalar `if (blk >= 0) & (blk_start < K_len) & (blk_start <= t_pos):` so zero HBM traffic and zero WMMA instructions execute. Once inside an active or ragged diagonal/tail block, drop per-element `mask=valid_tok` on `tl.load`; instead clamp `safe_tok = tl.minimum(blk_start + offs_bs, K_len - 1)` for unconditional 128-bit coalesced `K/V` loads and apply `tl.where(valid_tok[None, :], scores, -float("inf"))` before softmax (`339.8 us -> 324.0 us`, `1.049x` on `B=4, T=2048, K_len=2037, S=6, BS=32, G=16, D=64`, `max_abs_err=1.22e-4`).
   - *Counter-example*: Blindly clamping whole invalid/future blocks to block 0 without a wave-uniform skip wastes HBM bandwidth and WMMA on dead blocks, regressing to `0.595x` (`246.7 us -> 414.4 us` at `T=4096, S=8`), and propagates `NaN` via `0 * NaN` if the clamped target block contains uninitialized `NaN` values.

2. **Single-panel shift-invariant max-free softmax (`REDMAX`, `1.062x–1.161x`)**.
   - *Rule*: When all selected keys fit in a single panel (`S=1`, no cross-block online rescaling) and `Q`/`K` are bounded (e.g., QK-Norm or unit-scale embeddings where `|q . k * scale * log2e| <= 80`), omit `row_max = tl.max(scores, axis=1)` and `scores - row_max[:, None]`. Compute `p = tl.where(valid_tok[None, :], tl.exp2(scores), 0.0)` and `p / tl.sum(p, axis=1)` directly. On `gfx1100` (`G=16, BS=64, D=64`), removing the cross-lane `tl.max` reduction cut compiled scratch spills at the 256-VGPR ceiling from `41` down to `11` (`-73%`), delivering `1.062x` at `128` tokens (`50.27 -> 47.33 us`), `1.160x` at `512` tokens (`60.27 -> 51.96 us`), and `1.161x` at `8192` tokens (`171.40 -> 147.66 us`, `max_abs_err=1.95e-3`).
   - *Counter-example*: Never remove `row_max` in multi-block streaming online softmax or on unbounded logits: at `logit * log2e = 144`, `tl.exp2` overflows FP32 (`2^128`) and produces `inf / inf = NaN` across 100% of outputs (`131,072` NaNs verified).

3. **Adjacent-token GQA shared-block pair coalescing (`1.229x` high overlap vs `0.859x` random)**.
   - *Rule*: In GQA (`G=16` query heads per KV head), pack `2` adjacent query tokens (`t0, t1`) into one CTA (`M = 2 * G = 32` rows). Load `[32, D]` `Q` once; for each selected slot `s`, load both `b0 = Idx[t0, s]` and `b1 = Idx[t1, s]`. When `b0 == b1` (common in local/compressed causal windows), fetch `[BS, D]` `K` and `V` once from HBM and run a single `32 x BS` `tl.dot` with per-row causal masks (`145.62 -> 118.47 us`, `1.229x` at 87.5% pair overlap, `0.0` diff). When `b0 != b1`, execute an in-CTA 2-step exact fallback updating row slices `offs < G` and `offs >= G` separately.
   - *Counter-example*: Under 0% overlap (independent random block indices), the 2-token CTA hits the divergent 2-step fallback on every slot and regresses to `0.859x` (`136.62 -> 159.04 us`). Gate pair coalescing on structured/local block selection or empirical overlap `>= 50%`.

4. **Anti-pattern on RDNA3: Two-stage error-certified window `V`-mean bypass inside a mixed prefix/body launch (`0.899x–0.944x`)**.
   - Precomputing per-window `(v_mean, R_k, c1)` in a separate kernel and bypassing attention when `c1 * (exp(2 * ||q|| * R_k * scale) - 1) < eps` is mathematically sound (`0.0` error violations against `eps=0.0045`), but regresses end-to-end on `gfx1100` (`212.3 -> 236.2 us` at `WIN=128`; `1284.3 -> 1360.0 us` at `WIN=512`). Because Triton compiles both the fast `v_mean` branch and the full `else` WMMA loop into one kernel image, VGPR occupancy is pinned by the heavy exact path while the `12.5%` uncertified causal-prefix CTAs dictate total grid tail latency, leaving the extra stats-kernel HBM pass unamortized.
