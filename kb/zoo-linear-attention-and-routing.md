---
id: zoo-linear-attention-and-routing
title: Kernel Zoo — Gated DeltaNet Recurrence, Multimodal 3D M-RoPE, Sampler Top-K Filter & MoE Block Alignment
backend: triton
tags: [triton, gated_delta_rule_update, deltanet, linear_attention, recurrent, mrope, rotary, multimodal, topk_filter, sampling, masked_fill, moe_align_block_size, histogram, prefix_sum]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not use column-sliced in-register state tiles when state size overflows registers under Wave64 or narrow shared memory."
---

# Linear-Attention, Multimodal RoPE, Sampler Top-K & MoE Block Alignment Patterns

- **gated_delta_rule_update (Qwen3-Next / FLA Gated DeltaNet)**:
  - Each column `j` of the `[K, V]` (`128 x 128`) FP32 state matrix `H` updates independently across all `T` tokens (`hk = sum_k(H * k[:, None])`, `v_new = (v - hk) * beta`, `H += k[:, None] * v_new[None, :]`, `out = sum_k(H * (q * scale)[:, None])`).
  - Launch `grid = (cdiv(V, BV), B * HV)` with `BK = next_pow2(K)` (`128`) and `BV = 8` (prefill, saturating `108` SMs at `~8` state regs/thread) or `BV = 16, num_warps = 2` (`T = 1` decode). Keep `H` in FP32 registers across `for t in range(0, T)` (`0` HBM state round-trips) and match `F.normalize(..., eps=1e-6)` via `1.0 / tl.maximum(tl.sqrt(tl.sum(x * x, axis=0)), 1e-6)`.
  - Preserve untouched `initial_state` pool slots (`final_state = initial_state.clone()`); when `batch == 1`, store directly into `final_state` at `s_idx = tl.load(state_idx_ptr)` to eliminate extra `index_select` / `index_copy_` allocations.
- **mrope (Multimodal 3D Rotary Position Embedding)**:
  - Group all `HQ + HKV` heads of a token into **one token-fused CTA** (`grid = (tokens,)`) so the 3D section-mapped `cos` and `sin` rows (`axis = 0/1/2` computed analytically from `mrope_section` or `f % 3` interleaved rules) are loaded **once per token** into registers and broadcast across `[BLOCK_HQ, BLOCK_HALF]` and `[BLOCK_HKV, BLOCK_HALF]`, cutting `cos/sin` traffic by `17x–20x` and avoiding `.clone()` pre-copies (`~49%` faster than per-head 2D CTAs). Always copy `[rotary_dim : head_size]` unrotated tail channels when `rotary_dim < head_size`.
- **topk_filter (LLM Vocabulary Sampler Top-K Logit Masking)**:
  - Only the scalar `eff_k = min(top_k, V)`-th largest threshold `thr` is needed (`out = tl.where(x < thr, -float("inf"), x)`, retaining all boundary ties `== thr`). Pass `v` and `eff_k` as runtime scalars (not `tl.constexpr`) so nearby vocab sizes (`151936`, `152064`, `4002`, `4215`) share compiled binaries.
  - Cap single-CTA `tl.topk(x, K_PAD)` width at `BLOCK_V <= 2048` (`<= 4096` for huge batch); for `V > 2048` (e.g., `152K` vocab or small-batch `4K`), use a 2-stage L2 split-vocab reduction (`CHUNK_V = 1024..2048` Stage-1 `tl.topk` writing `n_chunks * K_PAD` candidates into L2, followed by Stage-2 `tl.topk` threshold + fused `-inf` masked write). Combine complementary small-batch / large-batch kernels with `campaign_sweep(mode="synthesize")`.
- **moe_align_block_size (Deterministic Zero-Atomic MoE Token Sorting & Padding)**:
  - `reference.py` (`torch.nonzero(flat_ids == expert)`) requires flat token indices within each expert bucket to appear in **strictly ascending order** (ruling out racy multi-CTA `tl.atomic_add` scatter) and exact dynamic output slicing (`sorted_buf[:n_pad]`).
  - Use a zero-atomic pipeline within shared-memory limits: (1) `TILE_N = 64` tiled `tl.histogram` (`[G, E]`), (2) per-expert 1D column `tl.cumsum` (`grid = (E,)`, `<= 4 KiB`/CTA), (3) single-CTA 1D expert block-padded prefix sum (`BLOCK_SIZE`-aligned `exp_base` + `num_tokens_post_pad`), and (4) parallel expert-block ID fill + deterministic intra-tile rank scatter (`intra_rank = tl.sum(((ids[:, None] == ids[None, :]) & (i[None, :] < i[:, None])).to(tl.int32), axis=1)`, `[64, 64]` = `16 KiB` << `163 KiB` shared-memory limit; avoid `TILE_N >= 256` where `[256, 256]` `int32` hits `256 KiB` `OutOfResources`).
- **moe_count_and_sort, moe_sum_reduce & fused_moe (Zero-Sync MoE Routing, Dual-BF16 Stage-2 & L2-Gated Reduction)**:
  - For unpadded `moe_count_and_sort`, `sorted_token_ids` has static length `N = T * top_k` (`0` `.item()` host syncs); when `N <= 128`, collapse histogram, inclusive prefix `cumsum`, and exact global stable rank (`sum_j((ids[j] < ids[i]) | ((ids[j] == ids[i]) & (j < i)))`) into **one 1-CTA kernel launch** (`~16 us` vs `9 ms` Python loop, `>500x` on decode).
  - For `fused_moe`, eliminate host `.item()` syncs by allocating `max_blocks = cdiv(N, BLOCK_M) + E` pre-filled with `expert_id = -1` (`if eid < 0: return` in Stage-1/Stage-2 CTAs), read `hidden_states` once in Stage-1 while fusing `Gate + Up + SwiGLU` into `[N, I]` FP32, and use **Dual-BF16 residual split** (`act_hi = act.to(bf16); act_lo = (act - act_hi.to(fp32)).to(bf16)`) in Stage-2 when the reference output contract is FP32 (`1e-4` tolerance) so `w2` is loaded once from HBM while achieving `16+` significand bits (`<1e-5` error) at Tensor Core speed. On `N_pairs <= 16..32` decode, bypass 5-kernel sorting and stream active experts directly with FP32 `tl.atomic_add` output reduction.
  - For `moe_sum_reduce` (`[T, top_k, H] -> [T, H]`), unroll `tl.static_range(0, TOP_K)` over wide `BLOCK_H = 1024` (`num_warps = 8`) tiles and gate `eviction_policy="evict_first"` strictly above the L2 cache capacity (`>36 MiB` on A100 `40 MiB` L2).
