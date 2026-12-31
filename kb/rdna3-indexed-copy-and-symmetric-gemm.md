---
id: rdna3-indexed-copy-and-symmetric-gemm
title: Barrier-free SGPR first-axis gather/scatter with odd-stride guard and packed triangular SYRK on gfx1100
backend: triton
arch: [gfx1100]
when_guard: "backend == 'rocm'"
wave_mode: wave32
card_type: technique-card
status: measured_single
verified: 2026-12-28
sources: [docs/campaign-lessons-flash-c600.md]
stage: q2_refine
tags: [gather, index_select, scatter, index_put, alignment, uint4, sgpr, syrk, symmetric_gemm, gram_matrix, hip]
derived_from: [index_first_axis, index_put_first_axis, syrk_gemm]
summary: Drop shared-memory index broadcast barriers in first-axis row gather in favor of uniform SGPR loads, guard 16-byte uint4 casts against odd row-width parity drift, separate async zeroing from scatter, and use 1D packed upper-triangular CTA indexing with mirror stores for large SYRK (A @ A^T).
boundary: "gfx1100 wave32 (ROCm 7.2, HIP C++ & Triton 3.5.1). Unconditional uint4 casts on odd BF16 row widths fault on unaligned rows; triangular Triton SYRK trails rocBLAS below M=2048."
---

# First-axis indexed copy and packed triangular SYRK on gfx1100

Migrated from XPUOJ `#23/#25/#93/#95` (First-Axis Gather/Scatter) and `#68` (`SYRK` / Gram Matrix) and verified on RX 7900 XTX (`gfx1100`, 128 MiB cold flush + 200 ms GPU preload, paired ABBA):

1. **First-axis row gather (`out[i] = src[idx[i]]`): Uniform SGPR scalar load beats `__shared__` broadcast + `__syncthreads()` (`1.445x` on short rows)**.
   - *Mechanism*: In one-CTA-per-row HIP/CUDA gather kernels, loading `idx[blockIdx.x]` on `threadIdx.x == 0` into `__shared__ int64_t` and calling `__syncthreads()` wastes LDS allocation and stalls all warps on an `s_barrier`. Because `blockIdx.x` is wave-uniform, having every thread read `const int64_t src_row = indices[blockIdx.x];` directly compiles to a scalar cache / SGPR load (`s_load_dwordx2`) with zero LDS and zero barriers.
   - *Measured gain*: On MoE/head-sized short rows (`M=65536, H=128` BF16, `16` `uint4` chunks/row), dropping `__shared__ + __syncthreads()` reduced latency from `116.22 us` to `80.42 us` (`1.445x`), outperforming `torch.index_select` (`90.63 us` -> `80.30 us`, `1.129x`). On wide HBM-saturated rows (`M=16384, H=4096` BF16), it remains `1.021x` faster than `torch.index_select` (`558.1 -> 546.8 us`, `0.0` error).
   - *Odd-stride 16-byte alignment trap (`H * sizeof(T) % 16 != 0`)*: When `H` is odd (e.g., `H = 4097` BF16 = `8194` bytes/row), `(base + src_row * H * 2) & 15` drifts with `src_row % 8` (`7,155 / 8,192` random rows measured unaligned to 16 bytes!). Never unconditionally `reinterpret_cast<const uint4*>` unless `(H * sizeof(T)) % 16 == 0`; inspect `((uintptr_t)s_ptr | (uintptr_t)d_ptr) & 15` per row or fall back to 16-bit coalesced copies (`0.0` error verified).

2. **First-axis scatter (`out = zeros(); out[idx] = val`): Keep `hipMemsetAsync` separate from vectorized scatter (`1.027x` vs PyTorch)**.
   - Without an inverse target-to-source map, fusing full-output zeroing and `out[idx[i]] = val[i]` into one kernel creates a cross-CTA write race where zeroing threads overwrite scattered rows. Queueing `hipMemsetAsync(dst, 0, bytes, stream)` followed immediately on the same stream by a `128`-thread `uint4` row-scatter kernel is race-free and beat `dst.zero_() + dst.index_copy_()` on `N=32768, M=16384, H=4096` BF16 (`877.49 -> 854.57 us`, `1.027x`, `0.0` error).

3. **Symmetric GEMM / Gram matrix (`C = A @ A^T`): Packed 1D upper-triangular CTA bijection + mirror store (`1.68x–1.78x` vs full Triton WMMA, `1.21x–1.73x` vs `rocBLAS` at `M=4096`)**.
   - *Mechanism*: Standard 2D `(N_t, N_t)` GEMM computes both triangles redundantly, while launching `(N_t, N_t)` and returning early on `pid_m > pid_n` wastes half of wave dispatch slots on empty CTAs. Instead, launch exactly `N_t * (N_t + 1) // 2` CTAs in 1D and map `p = tl.program_id(0)` to upper-triangular `(i <= j)` coordinates with integer rounding correction:
     ```python
     j = ((tl.sqrt(8.0 * p.to(tl.float32) + 1.0) - 1.0) * 0.5).to(tl.int32)
     if (j + 1) * (j + 2) // 2 <= p:
         j += 1
     if j * (j + 1) // 2 > p:
         j -= 1
     i = p - (j * (j + 1) // 2)
     ```
     Pair `BM=64, BK=32, num_warps=4, num_stages=2, waves_per_eu=2` (`144 VGPRs, 0 spills, 8 KiB LDS`), accumulate `acc += tl.dot(a_i, tl.trans(a_j))`, store `out_tile` to `(i, j)`, and when `i < j` mirror-store `tl.trans(out_tile)` to `(j, i)`.
   - *Measured gain & size crossover*: At `M=4096, K=1024`, CTA count drops from `4,096` to `2,080` and latency drops from `601.3 us` (full Triton) and `463.3 us` (`rocBLAS`) to `358.6–384.0 us` (`1.68x` vs full Triton, `1.21x` vs `rocBLAS`). At `M=4096, K=2048`, latency drops from `976.8 us` (full Triton) and `959.4 us` (`rocBLAS`) to `550.1–555.5 us` (`1.78x` vs full Triton, `1.73x` vs `rocBLAS`). At smaller `M <= 2048, K=1024`, `rocBLAS` (`190.3 us`) slightly edges out the `64x64` Triton tile (`202.6–207.5 us`, `0.92x`); apply the triangular Triton kernel at `M >= 4096` or when fusing epilogues (`alpha/beta`, Gram norms, diagonal masking).
