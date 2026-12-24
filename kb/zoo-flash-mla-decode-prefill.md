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
- **Triton MLA decode (`kv_lora_rank=512, qk_rope_head_dim=64`)**: Group query heads (`BLOCK_H=16`) with `tl.dot` so all heads share one KV latent load instead of re-reading KV per head. Split `D_V=512` into 2–4 chunks of `128` or `256` (e.g. `4 x 128`) plus `ROPE=64` (never hold a single `[16, 512]` FP32 `tl.dot` tile in registers at once, which causes severe VGPR spills!). For `Q @ K^T`, keep `q` and `k` in native `bfloat16` (`tl.dot(q_bf16, tl.trans(k_bf16))` accumulates in `fp32` at full WMMA speed with zero bias), and for `P @ V` keep `P` and `V` accumulation in `fp32` (do NOT truncate `p.to(tl.bfloat16)` before `P @ V`, which causes `signed_ulp_bias > 0.15 ULP` oracle rejection!). When `seq_len <= 512` (or `num_splits == 1`), emit directly in one kernel without intermediate split buffers or host `.item()` syncs.
- **Shape-specialized dispatch**: Decode and prefill optima frequently exhibit mixed effects across shapes. Bank both specialists in `Archive.PerCaseBest` and synthesize `dispatch_router.h` via `bench router-fit`.
