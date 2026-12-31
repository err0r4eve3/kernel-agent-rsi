---
id: rdna3-prefix-scan-and-stream-compaction
title: Two-regime row-wise cumsum dispatch and host-free 3-stage order-preserving unpad on gfx1100
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/campaign-lessons-flash-c600.md]
stage: q2_refine
tags: [cumsum, prefix_scan, unpad, stream_compaction, varlen, host_free, graph_safe, non_atomic]
derived_from: [rowwise_cumsum, unpad_sequence]
summary: Dispatch row-wise cumsum to a monolithic 8-warp single-tile tl.cumsum for N <= 4096 and a 1-wave register-carry stripe loop for N >= 8192; implement variable-length sequence unpadding via a deterministic 3-stage count-scan-2D-copy pipeline instead of order-breaking atomics or host-synchronizing nonzero indexing.
boundary: "gfx1100 wave32 (ROCm 7.2, Triton 3.5.1). Single-wave stripe cumsum regresses vs monolithic block scan when N <= 4096; atomic stream compaction violates token monotonicity."
---

# Row-wise prefix scan and deterministic stream compaction on gfx1100

Migrated from XPUOJ `#102` (Cumsum) and `#131` (Unpad Sequence) and calibrated via 128 MiB cold-cache + 200 ms GPU-preload ABBA microbenchmarks on RX 7900 XTX (`gfx1100`):

1. **Two-regime row-wise `cumsum` dispatch (Triton vs raw CUDA inversion at `N <= 4096`)**.
   - *Regime A (`N <= 4096`): Monolithic single-CTA `BLOCK_N = next_pow2(N)` with `num_warps=8` (`1.86x–2.09x` vs `torch.cumsum`)*. Unlike raw CUDA C++ where warp-per-row stripe loops win down to `N = 4096`, Triton's `tl.cumsum(x, axis=0)` on a full row loaded once into registers lowers to fast wave32 DPP/LDS tree scans without loop-carried dependencies:
     - `8192 x 1024`: monolithic `8`-warp `110.7 us` vs `torch.cumsum` `231.2 us` (`2.09x`) and vs `1`-wave stripe `291.0 us` (`2.63x` faster than stripe).
     - `4096 x 2048`: monolithic `8`-warp `121.6 us` vs `torch.cumsum` `225.7 us` (`1.86x`) and vs `1`-wave stripe `217.1 us` (`1.79x` faster than stripe).
     - `2048 x 4096`: monolithic `8`-warp `114.3 us` vs `torch.cumsum` `212.7 us` (`1.86x`) and vs `1`-wave stripe `165.6 us` (`1.45x` faster than stripe).
   - *Regime B (`N >= 8192`, exceeding comfortable single-tile register footprint): Single-wave register-carry stripe scan (`ROWS=4, STRIPE=256, num_warps=1`) beats both `torch.cumsum` (`1.69x`) and two-stage global-buffer block scan (`1.41x`)*. At `2048 x 16384`, keeping `carry = tl.zeros([ROWS], tl.float32)` in registers across `for c0 in range(0, N, 256):` avoids writing and re-reading a `128 MiB` FP32 partial-scan tensor to HBM, finishing in `501.6 us` vs `705.9 us` (two-stage chunk-1024 global scan) and `850.0 us` (`torch.cumsum`), `max_abs_err = 3.8e-6`.
   - *Ordering rule*: Each thread/stripe must process contiguous columns `[c0, c0 + STRIPE)`; strided column assignment `(tid, tid + BLOCK)` scrambles prefix accumulation order.

2. **Host-free 3-stage deterministic 2D `unpad_sequence` (`1.192x` vs PyTorch `x[mask]`, zero D2H sync)**.
   - *Anti-pattern 1 (Correctness failure)*: Compressing active rows `[total_tokens, D]` with `base = tl.atomic_add(Counter, block_cnt)` scrambles cross-CTA block completion order (`atomic_compaction_monotonic = False` verified on `gfx1100`), corrupting causal token positions.
   - *Anti-pattern 2 (Graph break & host stall)*: `x[mask.bool()]` invokes `at::nonzero`, forcing a GPU->CPU synchronization to read `nnz` before allocating and launching the gather kernel.
   - *Validated 3-stage pipeline*:
     1. **Block count**: `num_blocks = cdiv(T, 256)` CTAs count non-zero mask entries per 256-token tile into `counts[num_blocks]`.
     2. **1-CTA exclusive scan + rank scatter**: A `1`-CTA kernel computes `offsets = tl.cumsum(counts) - counts` and writes scalar `*total_nnz_dev = tl.sum(counts)`, followed by `num_blocks` CTAs writing `kept_idx[offsets[bid] + local_rank] = tok_id` via intra-tile `tl.cumsum(valid) - valid`.
     3. **2D column-tiled upper-bound copy**: Launch `(T, cdiv(D, 1024))` CTAs with `eviction_policy="evict_first"`; each CTA reads `nnz = tl.load(total_nnz_dev)` and immediately `return`s if `out_row >= nnz`, otherwise copies `1024` BF16 elements (`2 KiB`) from `src[kept_idx[out_row]]`. Splitting `D=4096` across the second grid axis (`4` column blocks) raised `T=32768, D=4096` (35% keep) throughput from `0.98x` (1D row loop) to `1.192x` over PyTorch `x[mask]` (`547.36 -> 459.27 us`, exact `0.0` bit error, fully CUDA/HIP-Graph capturable).
