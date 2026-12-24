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
- **Decode (`total_tokens == 1`) zero-copy views & dedicated micro-kernel**: when an operator transforms only part of an input tensor (e.g., Q and K in `fused_qkv_rope` with `qkv_bias is None`), allocate output only for the transformed slice (`qk`) and return the untouched slice (`v = qkv_2d[:, qk_n:].view(...)`) as a zero-copy tensor view. Precompute shape tuples in `__init__` to cut per-call Python dispatch overhead, and specialize a mask-free `1 head/CTA` (`num_warps=2`) fast kernel.
- **Low-arithmetic-intensity elementwise / gated activations (`silu_and_mul`)**: avoid software `while row < M` persistent grid loops with low occupancy (`num_warps=1`), which lose `20%–35%` to pointer-stepping/branch overhead on `gfx1100`. Prefer a loop-free 2D aligned static grid (`(H // 512, (M + 1) // 2)` with `BLOCK_M=2, BLOCK_H=512, num_warps=4` when `H % 512 == 0`, or `(H // 256, (M + 3) // 4)` with `BLOCK_M=4, BLOCK_H=256, num_warps=4` when `H % 256 == 0`) so hardware workgroup scheduling saturates all 96 CUs without loop overhead.
- Use `cache_modifier=".cg"` on read-once streaming loads and `cache_modifier=".cs"` on write-once outputs for bandwidth-bound kernels; prefer `tl.exp2(x * 1.4426950408889634)` over `tl.exp(x)`.
- Eliminate extra host/GPU copies in `forward`: avoid unnecessary `.to(dtype)`, `.contiguous()`, `torch.cumsum`, or `torch.cat` before launching `@triton.jit`.
- For low-variance timing on ROCm, reuse a single non-blocking stream (avoid idle extra streams or background waiting events that inflate `hipEventRecord`/small-kernel latency), and run a same-input `torch.equal` determinism check to catch silent >64 KB LDS out-of-bounds reads on ROCm 6.x.
- On CDNA (e.g., MI300X), calibrate cold-flush buffer size to the locally probed Infinity Cache/MALL capacity and tune `waves_per_eu` / `GROUP_SIZE_M` via `--arch-spec` rather than copying CUDA defaults.
