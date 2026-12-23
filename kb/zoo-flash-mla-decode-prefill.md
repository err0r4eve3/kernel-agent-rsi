---
id: zoo-flash-mla-decode-prefill
title: Kernel Zoo — FlashMLA Decode vs Prefill Regimes
backend: generic
tags: [flash_mla, mla, deepseek, decode, prefill, split-kv, paged-kv, attention]
---
# Kernel Zoo: FlashMLA Decode vs Prefill

- **Shared latent KV**: Multi-head Latent Attention (MLA) stores one compressed KV latent vector per token across all query heads. During decode (`seq_q = 1`), arithmetic intensity scales with `num_heads_q / kv_dtype_bytes` — low `num_heads_q` (or BF16 KV) is memory-bandwidth-bound, while high `num_heads_q` with FP8 KV crosses the ridge point into compute-bound.
- **Split-KV parallelism**: When `batch * num_heads_q` does not saturate all CUs/SMs in a single wave, split `seq_kv` across CTAs, store partial `(out, lse)` per split, and fuse or run a small combine pass. Do NOT split KV if `waves > 2` and combine overhead dominates.
- **Double-buffered paged KV loads**: Overlap asynchronous global-to-shared prefetch of paged KV block `k+1` with MMA/dot-product math on block `k`.
- **Triton MLA decode (`kv_lora_rank=512, qk_rope_head_dim=64`)**: Group query heads (`BLOCK_H=16`) with `tl.dot` so all heads share one KV latent load instead of re-reading KV per head. Split `D_V=512` and `ROPE=64` (never pad 576 to `BLOCK_Q=1024`), and reuse `k0` directly as `v`. When `seq_len <= 512`, emit directly in one kernel to skip `torch.cumsum`, `part` allocation, combine launch, and `out.to(q.dtype)`.
- **Shape-specialized dispatch**: Decode and prefill optima frequently exhibit mixed effects across shapes. Bank both specialists in `Archive.PerCaseBest` and synthesize `dispatch_router.h` via `bench router-fit`.
