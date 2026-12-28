---
id: zoo-sparse-attention-dsa
title: Kernel Zoo — Dynamic Sparse Attention (DSA) Top-K Gather
backend: generic
tags: [sparse_attn, dsa, top-k, indexer, gather, attention, deepseek, half128_skip, maca, wave64, butterfly-shuffle, k_scale]
card_type: technique-card
derived_from: [dsa_sparse_attention]
status: measured
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not assume contiguous KV page reuse when top-K sparse indices are uniformly random across pages."
---

# Kernel Zoo: Dynamic Sparse Attention (DSA)

- **Effective KV floor**: Model HBM bytes with `min_hbm_bytes` using `top_k` attended tokens plus 4-byte index loads per `(batch, seq_q, top_k)`. Always run `bench roofline` before optimizing to verify whether the indexer or the sparse value gather dominates.
- **Shape-adaptive routing & sparse tail early-exit (`half128_skip`)**: Split decode routes by sequence/page count; when a trailing split block detects `sIdx[half] == -1`, skip the upper half QK and PV MMA immediately (major mean and P95 latency drop on sparse traces).
- **MACA 64-lane Golden Epilogue (`H_idx = 64`)**: Map 1 index head per lane across one 64-lane wavefront and reduce the 64-head weighted sum via 6 butterfly register shuffles (`32 -> 16 -> 8 -> 4 -> 2 -> 1`), avoiding WSM and cross-wavefront barriers. Fold positive `q_scale` into `weights` and hoist `k_scale` outside `ReLU` and the cross-head sum.
- **Coalesced gather, precision compression & 1-wave alignment**: Align sparse gather to BF16-pair / wide vectorized loads along `head_dim`, test BF16 intermediate score compression when within accuracy tolerance, and align Split-KV grid size to `num_tokens * num_splits ≈ k * multiProcessorCount` (read runtime `multiProcessorCount`).
- **Fused online softmax, 64 KiB LDS budget & explicit input strides**: Never materialize the full `[seq_q, top_k]` score matrix in global memory. Keep running `(m, l, acc)` state in registers, keep `BLOCK_K <= 32` with `num_stages=1` or tile `head_dim_ckv=512` in `4 x 128` (or `2 x 256`) chunks so shared/LDS stays under 64 KiB/CTA (`OutOfResources`) and VGPRs do not spill, use native `bfloat16` `tl.dot` for `Q @ K^T` with `fp32` accumulators, and pass explicit `q_nope.stride(0), q_nope.stride(1)`, `q_pe.stride(0), q_pe.stride(1)`, `sparse_indices.stride(0)` (never hardcode `t * (H * DC)` on non-contiguous input views). Clamp `-1` padding indices to `0` before address arithmetic and mask scores to `-inf` before softmax.
- **Flattened vs paged index semantics**: When `sparse_indices` range exceeds `num_pages` (i.e. `0 .. num_pages*page_size - 1`, matching `ckv_cache.reshape(-1, D)`), decompose `pg = safe_idx // page_size` and `slot = safe_idx - pg * page_size`, addressing `pg * ckv.stride(0) + slot * ckv.stride(1)`.
- **Empty-tile & prefix `-1` early exit (5x–10x on sparse traces)**: Real serving traces often have `valid_fraction = 5%–25%` with `-1` padding (`prefix_packed` or clustered). Inside the Split-K / `BN` loop, load `idx` first and check `if tl.max(idx, 0) >= 0:` before issuing the 5 `ckv`/`kpe` global gathers and 5 `tl.dot` calls (or exit/skip empty splits when all indices in `[start, end)` are `< 0`), and pass `mask=valid[:, None]` on `ckv`/`kpe` loads so padded lanes never fetch page 0 from HBM. For scattered `-1` padding across `topk=2048`, a dedicated 1-CTA-per-token `_compact_kernel` using `tl.cumsum(valid.to(tl.int32), axis=0) - 1` writes compacted indices and `cnt` on-device (zero D2H sync) so QK loops `range(0, cnt, BLOCK_N)` with zero wasted tiles (`m1-flash` `23.20x CONFIRMED` on `gfx1100`).
- **Adaptive Split-K & zero-combine single-pass for larger `num_tokens`**: Use high Split-K (`S=32..64`) for small `T=1..4` to fill 96 CUs, but scale `S` down (`S = 1` when `T >= 48..64`, or `S = max(1, min(32, 96 // T))`) and write `out`/`lse` directly when `S == 1` to eliminate `[T, S, 16, 512]` FP32 intermediate HBM traffic and the second `_combine` launch, while slicing `DC=64` or streaming `acc` chunks if VGPR spills (`n_spills > 0`) occur.
- **Mixed-effects caution**: Small `top_k` shapes are often launch- or single-wave-chain-bound; do not chase vector instruction micro-tweaks below the launch floor.
