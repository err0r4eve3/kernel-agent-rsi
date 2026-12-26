---
id: zoo-sparse-attention-dsa
title: Kernel Zoo — Dynamic Sparse Attention (DSA) Top-K Gather
backend: generic
tags: [sparse_attn, dsa, top-k, indexer, gather, attention, deepseek, half128_skip, maca, wave64, butterfly-shuffle, k_scale]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not assume contiguous KV page reuse when top-K sparse indices are uniformly random across pages."
---

# Kernel Zoo: Dynamic Sparse Attention (DSA)

- **Effective KV floor**: Model HBM bytes with `min_hbm_bytes` using `top_k` attended tokens plus 4-byte index loads per `(batch, seq_q, top_k)`. Always run `bench attention-roofline` before optimizing to verify whether the indexer or the sparse value gather dominates.
- **Shape-adaptive routing & sparse tail early-exit (`half128_skip`)**: Split decode routes by sequence/page count; when a trailing split block detects `sIdx[half] == -1`, skip the upper half QK and PV MMA immediately (major mean and P95 latency drop on sparse traces).
- **MACA 64-lane Golden Epilogue (`H_idx = 64`)**: Map 1 index head per lane across one 64-lane wavefront and reduce the 64-head weighted sum via 6 butterfly register shuffles (`32 -> 16 -> 8 -> 4 -> 2 -> 1`), avoiding WSM and cross-wavefront barriers. Fold positive `q_scale` into `weights` and hoist `k_scale` outside `ReLU` and the cross-head sum.
- **Coalesced gather, precision compression & 1-wave alignment**: Align sparse gather to BF16-pair / wide vectorized loads along `head_dim`, test BF16 intermediate score compression when within accuracy tolerance, and align Split-KV grid size to `num_tokens * num_splits ≈ k * multiProcessorCount` (read runtime `multiProcessorCount`).
- **Fused online softmax, 64 KiB LDS budget & explicit input strides**: Never materialize the full `[seq_q, top_k]` score matrix in global memory. Keep running `(m, l, acc)` state in registers, keep `BLOCK_K <= 32` with `num_stages=1` or tile `head_dim_ckv=512` in `4 x 128` (or `2 x 256`) chunks so shared/LDS stays under 64 KiB/CTA (`OutOfResources`) and VGPRs do not spill, use native `bfloat16` `tl.dot` for `Q @ K^T` with `fp32` accumulators, and pass explicit `q_nope.stride(0), q_nope.stride(1)`, `q_pe.stride(0), q_pe.stride(1)`, `sparse_indices.stride(0)` (never hardcode `t * (H * DC)` on non-contiguous input views). Clamp `-1` padding indices to `0` before address arithmetic and mask scores to `-inf` before softmax.
- **Mixed-effects caution**: Small `top_k` shapes are often launch- or single-wave-chain-bound; do not chase vector instruction micro-tweaks below the launch floor.
