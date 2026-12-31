---
id: flash-mla-split-kv-lse
title: Kernel Zoo — FlashMLA Split-KV, LSE Merge, FP8 NoPE/RoPE & Numerical Triage
backend: generic
tags: [flash_mla, split-kv, lse, fp8, rope, nope, vertical-split, numerical-diag, tp, dp-attention, fnuz, w8a8, 656b, empty-split]
derived_from: [mla_paged_decode, mla_decode_attention, mla_paged_prefill_causal, mla_ragged_prefill_causal]
card_type: technique-card
status: measured
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not enable Split-KV when kv_len is short enough for a single-kernel launch or when empty splits lack LSE=-inf guards."
when_guard: "op_class in ['attention', 'other']"
---

# Kernel Zoo: FlashMLA Split-KV & Numerical Triage

- **Mixed-precision latent accounting & 656B WSM/swizzle alignment**: Model MLA KV bytes separately as `d_nope * kv_dtype_bytes + d_rope * rope_dtype_bytes + ceil(d_nope/128) * 4`. For the standard `656 B` token layout (`512 B` FP8 NoPE + `16 B` FP32 scale + `128 B` BF16 RoPE), a 64-token page occupies `41.0 KiB` (2-stage full-page double buffer = `82 KiB`, exceeding a 64 KiB AP WSM ceiling), and `656 = 41 * 16` is 128-bit global-aligned but not 64/128/256 B WSM swizzle-aligned. Shrink `B_c` to `{16, 32}` (relative to `wsm_bytes_per_ap` from `--arch-spec`) and decouple NoPE/Scale/RoPE buffers. Under software FP8→BF16 decode, `32` NoPE + `4` RoPE steps of `16x16x16bf16` accumulate seamlessly into one FP32 accumulator (apply each per-128 scale every 8 steps).
- **Split-KV trade-off & empty-split `mid_out * 0.0 = NaN` guard**: Enable two-stage Split-KV + LSE combine only when `wave_efficiency < 0.65` AND `seq_kv > 1024` (or long ragged paged batches starve CUs, e.g. `gfx1100` `mla_paged_decode` `116.55x`). For short contexts (`seq_kv <= 1024`), keep a single-launch fused online-softmax kernel: disabling dual-kernel Split-KV for `kv_len <= 1024` on A100 (`BLOCK_N=16`, 3-stage `cp.async`) sped up `mla_decode_attention` by `2.14x` (`44.21 -> 20.65 us`); on L4 `ctx_len=128..256`, 2-launch Split-KV ran at `0.57x`; on `gfx1100` short Atrex MLA regressed to `0.89x`. When splitting `seq_kv` across CTAs (e.g. `suggested_num_splits` from `bench roofline`), write FP32 partial `(O, LSE)` only when overhead stays under 15% of HBM traffic. When `mid_out` is allocated with `torch.empty` and Stage-1 exits early on empty splits (`t_start >= t_end`, writing only `mid_lse = -inf`), recycled VRAM bytes in `mid_out` can hold `NaN`/`±Inf`, and IEEE-754 `Inf * 0.0 = NaN`! Stage-2 Combine MUST mask the `tl.load` of `mid_out` itself with `s_valid = (lse > float("-inf"))[:, None]` (`other=0.0`) in addition to `w = tl.where(lse > float("-inf"), tl.exp2(lse - lse_max), 0.0)`, and handle `lse_max == -inf` (`seq_len == 0`) by storing `0.0`.
- **Vertical accumulator split (`O_L / O_R`)**: Partition wide output tiles (e.g. `d_v = 512`) into two halves across warps/warpgroups to keep register pressure below spill thresholds.
- **TP vs DP-Attention arithmetic intensity boundary**: Absorbed MLA decode arithmetic intensity scales linearly with `local_heads_q / kv_dtype_bytes`. Full-head single-rank (TP=1, e.g. 128 heads) crosses into compute-bound on many accelerators, but wide TP sharding (e.g. TP8 -> 16 local heads) divides AI by TP and drops the kernel back into memory-bandwidth-bound. Pair MLA with DP-Attention instead of wide TP when optimizing decode compute utilization.
- **Numerical failure triage (`diag numerical`)**:
  - `CONSTANT_SCALE_ERROR`: check `1/sqrt(d)`, missing `LOG2E` after switching `expf -> exp2f`, Split-KV LSE rescale factor, or FP8 dialect exponent-bias mismatch (`fnuz` FP8 on CDNA3/MI300X vs OCP FP8 differs by 1 exponent bias -> exact 2x scale error).
  - W8A8 MLA mixed-precision guard: never cast `kv_c_normed` to `int8` on paths where `_kv_b_proj` weights are non-INT8.
  - `BOUNDARY_TAIL_ERROR`: check non-multiple-of-`BLOCK_N` tail masking and DSA sparse top-K `-1` sentinel guards.
  - `WARP_OR_SPLIT_REDUCTION_ERROR`: check 64-lane shuffle offset `32` and partial-LSE combine order.
