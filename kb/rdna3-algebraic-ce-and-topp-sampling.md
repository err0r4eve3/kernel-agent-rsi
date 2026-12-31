---
id: rdna3-algebraic-ce-and-topp-sampling
title: Zero-materialization algebraic label-smoothing cross-entropy and bitwise zero-sort Top-P on gfx1100
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/campaign-lessons-flash-c600.md]
stage: q2_refine
tags: [cross_entropy, label_smoothing, logsumexp, atomic_add, top_p, nucleus_sampling, radix_select, vocab_reduction]
derived_from: [label_smoothing_cross_entropy, topp_renorm_probs]
summary: Eliminate [B, V] intermediate tensors in label-smoothing cross-entropy via single-pass 3-statistic online reduction plus 2-stage non-atomic row-loss averaging, and replace O(V log V) sorting in Top-P nucleus renormalization with a bounded 30-step IEEE-754 int32 bitwise threshold search.
boundary: "gfx1100 wave32 (ROCm 7.2, Triton 3.5.1). Bitwise int32 order bijection requires non-negative FP32 probabilities in [0, 1]; signed logits require sign-bit flipping."
---

# Large-vocabulary cross-entropy and Top-P nucleus primitives on gfx1100

Verified on RX 7900 XTX (`gfx1100`, ROCm 7.2, Triton 3.5.1) under 128 MiB cold L2/Infinity Cache flush + 200 ms GPU preload with paired two-direction ABBA timing:

1. **Zero-materialization algebraic Label-Smoothing Cross-Entropy (`5.93x–8.85x` vs PyTorch eager, `1.32x–1.61x` vs `torch.compile`)**.
   - *Algebraic reduction*: Never materialize `log_softmax` or dense `true_dist` (`[B, V]` FP32 costs `1.00 GiB` / `1.07 GB` at `4096 x 65536`). Rewrite per-row label-smoothing loss (`eps = label_smoothing`) into three streaming scalars accumulated in a single `for v0 in range(0, V, BLOCK_V)` loop (`BLOCK_V=4096, num_warps=8, num_stages=1`):
     - Online maximum `m_new = tl.maximum(m_i, tl.max(x, axis=0))`
     - Rescaled exponential sum `d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)`
     - Plain logit sum `s_i += tl.sum(tl.where(mask, x, 0.0), axis=0)`
     Then compute `lse = m_i + tl.log(d_i)`, load scalar `z_y = tl.load(row_ptr + target)`, and emit `loss_i = lse - (1.0 - eps) * z_y - (eps / V) * s_i` directly (`~35–50 VGPRs, 0 spills, 32 B Triton shared scratch`).
   - *Two-stage row-loss reduction over global `atomicAdd` (`1.34x–1.71x` faster)*: Writing `row_loss[row]` and `valid[row]` without atomics (handling `target == ignore_index` via early `0.0` store) followed by a tiny `1`-CTA reduction kernel beat cross-CTA global `tl.atomic_add` contention by `1.714x` on `2048 x 32768` (`513.11 -> 299.43 us`) and `1.343x` on `4096 x 65536` (`952.78 -> 709.64 us`).
   - *Measured end-to-end gain*: On `4096 x 65536` BF16 logits, peak allocated memory dropped from `2,916.3 MiB` (eager) to `868.2 MiB` (`-2.0 GiB`), while latency dropped from `6,444.6 us` (eager) and `1,162.8 us` (`torch.compile`) to `724.3 us` (`8.90x` vs eager, `1.61x` vs `torch.compile`, `max_abs_err = 9.54e-7`).

2. **Bitwise IEEE-754 zero-sort Top-P nucleus threshold search (`10.99x` at `V=65536`, `3.66x` at `V=128256`)**.
   - *Mechanism*: Normalized probabilities `p in [0.0, 1.0]` have IEEE-754 sign bit `0` and bit 30 `0` (`1.0f == 0x3f800000`), so `p.to(tl.int32, bitcast=True)` is a strictly monotonic bijection onto `[0, 0x3f800000]`. Instead of launching `torch.sort` + `torch.cumsum` (which writes multi-hundred-MiB sorted values, 64-bit indices, and prefix buffers), assign one CTA per row (`BLOCK_V=4096, num_warps=8`) and locate the exact IEEE-754 cutoff bit-pattern `thresh_i32` from MSB to LSB:
     ```python
     thresh_i32 = tl.full([], 0, dtype=tl.int32)
     one_i32 = tl.full([], 1, dtype=tl.int32)
     for step in range(30):
         cand_i32 = thresh_i32 | (one_i32 << (29 - step))
         mass_ge = 0.0
         for v0 in range(0, V, BLOCK_V):
             offs = v0 + tl.arange(0, BLOCK_V)
             p = tl.load(row_in + offs, mask=offs < V, other=0.0).to(tl.float32)
             mass_ge += tl.sum(tl.where((offs < V) & (p.to(tl.int32, bitcast=True) >= cand_i32), p, 0.0), axis=0)
         if mass_ge >= top_p:
             thresh_i32 = cand_i32
     ```
   - *Compiler discipline*: Always write the bit search as a bounded `for step in range(30):` loop rather than `while lo < hi:`; on ROCm Triton 3.5.1, bounded `range(30)` compiles to `~28–30 VGPRs, 0 spills, 32 B Triton shared scratch` (whereas `while` loops inflate live ranges by `+80` VGPRs).
   - *Measured gain & tie safety*: Using `p_i32 >= thresh_i32` naturally includes exact probability ties at the cutoff value. Latency dropped from `17,706.5 us` to `1,611.7 us` (`10.99x`) on `512 x 65536` and from `68,688.7 us` to `18,782.0 us` (`3.66x`) on `1024 x 128256` (`max_abs_err = 1.57e-5`, zero global scratch memory). For `V <= 65536`, almost the entire row stays hot in L2/Infinity Cache across bit steps; for `V >= 131072` at large batch sizes, aggregate row working sets exceed the 96 MiB Infinity Cache, so a coarse 8-bit exponent histogram pre-pass can further cut HBM sweeps from 30 down to 3–4.
