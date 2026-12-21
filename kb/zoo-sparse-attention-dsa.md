---
id: zoo-sparse-attention-dsa
title: Kernel Zoo — Dynamic Sparse Attention (DSA) Top-K Gather
backend: generic
tags: [sparse_attn, dsa, top-k, indexer, gather, attention, deepseek]
---
# Kernel Zoo: Dynamic Sparse Attention (DSA)

- **Effective KV floor**: Model HBM bytes with `min_hbm_bytes` using `top_k` attended tokens plus 4-byte index loads per `(batch, seq_q, top_k)`. Always run `bench attention-roofline` before optimizing to verify whether the indexer or the sparse value gather dominates.
- **Coalesced gather vs random scatter**: Sort or bucket selected indices within each tile when locality exists; prefer wide vectorized loads along the contiguous head dimension (`head_dim`).
- **Fused online softmax**: Never materialize the full `[seq_q, top_k]` score matrix in global memory. Keep running `(m, l, acc)` state in registers and accumulate tiles in-place.
- **Mixed-effects caution**: Small `top_k` shapes are often launch- or single-wave-chain-bound; do not chase vector instruction micro-tweaks below the launch floor.
