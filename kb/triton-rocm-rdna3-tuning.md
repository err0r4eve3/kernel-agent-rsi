---
id: triton-rocm-rdna3-tuning
title: Triton GPU Tuning — ROCm RDNA3 (gfx1100) & Generic Launch Discipline
backend: triton
tags: [triton, rocm, rdna3, gfx1100, wave32, num_warps, cache_modifier, launch, fusion, inline_asm, sfu, rope, silu]
---
# Triton ROCm RDNA3 (gfx1100) & Launch Tuning

- Use `num_warps` in `1, 2, 4, 8` for general masked tiled loops on WSL2 ROCm `gfx1100`. For exact power-of-2 single-shot row reductions (e.g., RMSNorm where `N_COLS == BLOCK >= 2048`), you may also test `num_warps=16` (for `BLOCK >= 2048`) or `32` (for `BLOCK >= 8192`) with an `N_COLS == BLOCK` unmasked branch, `cache_modifier=".cg"`/`".cs"`, and `tl.rsqrt`.
- **RDNA3 native single-cycle SFU transcendentals (`v_exp_f32` / `v_cos_f32` / `v_sin_f32`)**: on `gfx1100`, `tl.cos` / `tl.sin` emit multi-instruction range reduction. For latency-critical micro-kernels (e.g., `M=1` decode RoPE), emit legal AMDGCN VALU SFU instructions via `tl.inline_asm_elementwise` (**note**: AMDGCN `v_cos_f32` / `v_sin_f32` take **turns in `[0, 1)`**, i.e., `radians / (2 * pi)`, NOT radians!):
  ```python
  exp_arg = offs.to(tl.float32) * (-math.log2(rope_base) * 2.0 / rope_dim)
  inv_freq = tl.inline_asm_elementwise("v_exp_f32 $0, $1", "=v,v", [exp_arg], dtype=tl.float32, is_pure=True, pack=1)
  turns = pos * inv_freq * (1.0 / (2.0 * math.pi))
  turns = turns - tl.floor(turns)
  c = tl.inline_asm_elementwise("v_cos_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1)
  s = tl.inline_asm_elementwise("v_sin_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1)
  ```
  *Scope boundary*: native SFU inline asm pays off only on latency/VALU-bound micro-kernels (e.g., `M=1` decode RoPE); on DRAM-bandwidth-bound kernels (e.g., large `silu_and_mul`), `v_exp_f32` matches `tl.sigmoid` to within `0.05%` because math latency is fully hidden behind memory traffic.
- **Decode (`total_tokens == 1`) zero-copy views & dedicated micro-kernel**: when an operator transforms only part of an input tensor (e.g., Q and K in `fused_qkv_rope` with `qkv_bias is None`), allocate output only for the transformed slice (`qk`) and return the untouched slice (`v = qkv_2d[:, qk_n:].view(...)`) as a zero-copy tensor view. Precompute shape tuples in `__init__` to cut per-call Python dispatch overhead, and specialize a mask-free `1 head/CTA` (`num_warps=2`) fast kernel.
- **Low-arithmetic-intensity elementwise / gated activations (`silu_and_mul`)**: avoid software `while row < M` persistent grid loops with low occupancy (`num_warps=1`), which lose `20%–35%` to pointer-stepping/branch overhead on `gfx1100`. Prefer **1D row-major single-row tiles** (`row = pid // (H // BLOCK_N)`, `col_tile = pid % (H // BLOCK_N)` with `eviction_policy="evict_first"` above `54 MiB` working set to protect the `64 MiB` Infinity Cache), which preserve contiguous single-row DRAM page locality and beat multi-row `2D (BLOCK_M=4, BLOCK_H=256)` slicing by `6%–11%` on large `H=768/1536/2560` shapes (`2D` static grids remain a clean fallback over `while` loops).
- **Short-row reductions (`N <= 256`, e.g. MoE gating softmax + top-k)**: keep `1D (1 row/CTA, num_warps=1)` so the entire reduction stays inside one `wave32` (`0 B` LDS, `0` `s_barrier` via DPP/swizzle). Never pair `2D [BLOCK_M, N]` with `num_warps > 1` expecting 1 wave per row — Triton `BlockedEncoding` splits warps along inner `axis=1`, inflating `E=256` top-8 from `748` instructions (`0` LDS, `0` barriers) to `1,444` instructions (`64 B` LDS, `96` `ds_*`, `58` `s_barrier`, `-36%` latency). On `1D num_warps=1`, single-register `packed int64` `tl.max(packed, axis=0)` with merged `k=0` (`row_max` + `top-1`) emits fewer instructions (`748` vs `812`) and beats `tl.max(x, axis=0, return_indices=True)` by `~6%` across all shapes despite `return_indices=True` natively breaking ties by lowest index.
- Use `cache_modifier=".cg"` on read-once streaming loads and `cache_modifier=".cs"` on write-once outputs for bandwidth-bound kernels; prefer `tl.exp2(x * 1.4426950408889634)` over `tl.exp(x)`.
- Eliminate extra host/GPU copies in `forward`: avoid unnecessary `.to(dtype)`, `.contiguous()`, `torch.cumsum`, or `torch.cat` before launching `@triton.jit`.
- For low-variance timing on ROCm, reuse a single non-blocking stream (avoid idle extra streams or background waiting events that inflate `hipEventRecord`/small-kernel latency), and run a same-input `torch.equal` determinism check to catch silent >64 KB LDS out-of-bounds reads on ROCm 6.x.
- On CDNA (e.g., MI300X), calibrate cold-flush buffer size to the locally probed Infinity Cache/MALL capacity and tune `waves_per_eu` / `GROUP_SIZE_M` via `--arch-spec` rather than copying CUDA defaults.
