---
id: maca-porting-traps-and-dsl
title: Hardware Constraint — CUDA/Triton/TileLang to MXMACA Traps (TRAP_01-12)
backend: maca
tags: [maca, tilelang, triton, flagtree, cu-bridge, trap, mcmalloc, interleave4, block_m=8, wave64, allreduce, swizzle_bytes, kp22, kp23, kp24, kp25, kp26, kp29, kp30, kp31, kp40, gvmcnt, launch_bounds, mxfp4, byte_perm]
card_type: anti-strategy
status: measured
verified: 2026-12-26
arch: [maca, xcore1500, c600]
when_guard: "backend == 'maca'"
wave_mode: wave64
boundary: "Do not apply CUDA warp32 assumptions or PTX intrinsics on Wave64 MACA; re-verify toolchain traps after SDK upgrades."
---

# CUDA / Triton / TileLang → MXMACA Porting Traps (`TRAP_01–TRAP_12`)

Run static lint (`KP11–KP13`, `KP22–KP26`, `KP29–KP31`) before compiling or queuing any ported kernel on MACA.

| ID | Anti-Pattern | Consequence | Fix |
| --- | --- | --- | --- |
| `TRAP_01` | 32-bit mask `0xffffffff`, `__ballot_sync` into `uint32_t`, `>> 5` / `& 31`, shuffle start `offset=16` | Silent numerical corruption on lanes 32–63 or deadlock (`KP11`/`KP12`) | Use `0xFFFFFFFFFFFFFFFFULL`, `uint64_t`, `warpSize`, `>> 6`, `& 63`, shuffle loop from `warpSize >> 1` |
| `TRAP_02` | Triton `num_warps > 16` or `num_stages >= 3` copied from CUDA | `illegal num_warps` (>1024 threads under Wave64) or cache/compile failure (`KP25`) | Halve CUDA `num_warps` (legal set `{2, 4, 8, 16}`); cap `num_stages` to `{1, 2}` |
| `TRAP_03` | Unpadded power-of-two shared tile `buf[M][64\|128\|256]` or CUDA `ldmatrix` XOR formula | 32-bank WSM conflicts (15–40% slowdown) | Pad inner dim `128 -> 132` (+8 B) or use TileLang `swizzle_bytes=256` with `interleave4` weight layout |
| `TRAP_04` | Inline PTX (`cp.async`, `ldmatrix`, `mma.sync`, `lop3`) or complex template member kernels under `cucc` | Compile failure or slow scalar fallback | Translate under `#if defined(__MACA__) \|\| defined(__METAX__)` to `__builtin_mxc_load_global_async128` + `arrive_gvmcnt`, `__builtin_mxc_mma_16x16x16*`, `__builtin_mxc_byte_perm`; refactor to free functions |
| `TRAP_05` | Hardcoded NVIDIA SM grid constants (`108`, `132`, `216`, `264`, `78`) | Severe tail wave quantization (up to ~1.9× slower) (`KP23`) | Read `prop.multiProcessorCount` via `mcGetDeviceProperties`; for comm overlap use `k * (N_ap - N_comm)` |
| `TRAP_06` | `mcMalloc`/`cudaMalloc`/`torch.empty` buffer `>= 2 MB` left unzeroed before `atomicAdd` / Split-K accum | Passes `< 2 MB` unit tests, produces random NaNs in large-context production (`KP22`) | MXMACA only auto-zeroes allocations `< 2 MB`; always call `mcMemsetAsync` or `torch.zeros` |
| `TRAP_07` | TileLang `T.gemm` with `float16` accum or FlagTree `tl.dot` with `BLOCK_SIZE_M=8` | Compile error or backend ICE (`KP24`/`KP25`) | Force `float32` accumulator in TileLang `T.alloc_fragment`; enforce `BLOCK_M/N/K >= 16` (multiple of 16) in Triton `tl.dot`; avoid `T.serial` reductions |
| `TRAP_08` | Assuming native FP8 Tensor MMA beats BF16/software-FP8 on `xcore1000` or `xcore1500` | `xcore1000` lacks public native FP8 MMA; on C600-A `xcore1500`, native FP8 (`13.7 TFLOPS`, `61.25 cyc`) and BF8 (`15.5 TFLOPS`, `54.24 cyc`) builtins compile and pass numerically, but run slower than `mctlass` software FP8 (`16.1 TFLOPS`, `52.199 cyc`) and `3.1–3.6x` slower than native BF16 (`50.0 TFLOPS` 1-wave / `122.42 TFLOPS` 8-wave) | Default to BF16/FP16 (`16x16x16` + FP32 accum), INT8 W8A8 (`16x16x32i8`), or branchless software FP8→BF16 decode; only use native `xcore1500` FP8 MMA if a local microbench beats `mctlass` soft-FP8 |
| `TRAP_09` | TileLang/MACA `swizzle_bytes > 256` (`512` or `1024`) | WSM shared-memory overflow or instability (`KP26`) | Restrict `swizzle_bytes` to `{64, 128, 256}` |
| `TRAP_10` | Runtime stage indexing (`ks & 1`, `step % 2`, `^ 1`) on 2D register double-buffers (`LoadBuffer[2][N]`, `BMma[2][N]`) | Forces full local-memory spill under `mxcc` (~10× slowdown) (`KP29`) | Unroll stages with compile-time `0`/`1` literals (macros or `#pragma unroll` prologue loops) |
| `TRAP_11` | Partial `__builtin_mxc_arrive_gvmcnt(N>0)` in async `LDG_B*` pipeline without compiler barrier, or mixing scalar loads into the queue | Compiler reorders loads across `gvmcnt` wait counts, corrupting data (`KP30`) | Bracket with `STOP_REORDERING()` (`asm volatile("")`) and keep small scale loads synchronous outside the async queue |
| `TRAP_12` | Two-argument `__launch_bounds__(maxThreads, minBlocks)` under `mxcc` / `cu-bridge` | Build failure under `-Werror,-Wmaca-min-blocks-per-multiprocessor` (`KP31`) | Pass only `maxThreadsPerBlock` to `__launch_bounds__` |
| `TRAP_13` | `<mma.h>` / `nvcuda::wmma`, `__dp4a()`, or confusing row-major vs column-major operand order on `__builtin_mxc_mma_*` | Compile failure under standalone `cu-bridge` or transposed output `FAIL_CHECK` (`KP40`) | `__builtin_mxc_mma_16x16x16{f16,bf16,i8}(x, y, c)` computes `out[v]=sum_k X[(lane>>4)*4+v,k]*Y[lane&15,k]+c[v]` (`x=X[lane&15,(lane>>4)*4+0..3]`, `y=Y[lane&15,(lane>>4)*4+0..3]`): pass `(a, b, c)` for row-major `D[(lane>>4)*4+v][lane&15]=A*B^T`, or `(b, a, c)` for column-major `dst[((lane>>4)*4+v)*M + (lane&15)]`; keep `<=128` MTregs and use `__mckl_sdot4` |
| `TRAP_14` | Direct 16B `uint4` cast on odd-stride quantization blocks (`17B` `block_mxfp4`, `34B` `block_q8_0`) | Misaligned trap or 16-lane byte-load fallback (`~50 GB/s`, 3.5% HBM BW) | Align base pointer `addr & ~15ULL` to stage `uint4` chunks into LDS and extract shifted bytes with `__builtin_mxc_byte_perm` |
| `TRAP_15` | Multiplying `0.0` softmax weights against unmasked recycled KV-cache holes (`-kvu` / Paged KV) in FP16/BF16 MMA `P @ V` | Uninitialized `NaN` bit patterns trigger IEEE-754 `0.0 * NaN = NaN` and corrupt sampler `argmax` | Skip fully masked KV blocks and zero/sanitize non-finite FP16/BF16 `V` lanes on partially masked tiles before `P @ V` MMA |

## MACA DSL Priority (Autonomous Search)
- **Stage 1 default**: target `FlagTree Triton/TLE` (also evaluate vendor `mcTriton` `pipeline="cpasync", scenario="mla"`).
- **Stage 2 escalation**: drop to `McFlashInfer`-style `xcore1000`/`xcore1500` C++ templates only after profiling confirms a compiler ceiling.
- **Avoid**: investing search effort in `tilelang-metax` FP8/V3.2 paths (upstream stalled 2026-10 with open backend gaps #27/#28/#30/#32; C500 MoE GEMM reached only `50.2%` of `mcBLAS`, `117.25` vs `233.60 TFLOPS`; restrict to `xcore1000` BF16 prototype reference).

## Additional Wave64 P2P & Triton Safety Rules
- **P2P AllReduce sync (`custom_all_reduce`)**: never assume 32-lane independent sliding-window signal publishing on Wave64. Have `threadIdx.x < world_size` in one wave issue `__threadfence_system()` + `atomicExch_system` + poll.
- **TileLang weight layout**: for `T.gemm` on MACA, prepack `B` to `[K/4, N, 4]` (`interleave4`) and annotate `coalesced_width=4` (`uint2`, 128 B per 16-lane subgroup) or `8` (`uint4`, 256 B).
- **FlagTree masked loads**: avoid repeated `tl.load` from the same base pointer with different masks; load a single superset and select with `tl.where`.
