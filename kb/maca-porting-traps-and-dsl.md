---
id: maca-porting-traps-and-dsl
title: Hardware Constraint — CUDA/Triton/TileLang to MXMACA Traps (TRAP_01-08)
backend: maca
tags: [maca, tilelang, triton, flagtree, cu-bridge, trap, mcmalloc, interleave4, block_m=8, wave64, allreduce, kp22, kp23, kp24, kp25]
---
# CUDA / Triton / TileLang → MXMACA Porting Traps (`TRAP_01–TRAP_08`)

Run static lint (`KP11–KP13`, `KP22–KP25`) before compiling or queuing any ported kernel on MACA.

| ID | Anti-Pattern | Consequence | Fix |
| --- | --- | --- | --- |
| `TRAP_01` | 32-bit mask `0xffffffff`, `__ballot_sync` into `uint32_t`, `>> 5` / `& 31`, shuffle start `offset=16` | Silent numerical corruption on lanes 32–63 or deadlock (`KP11`/`KP12`) | Use `0xFFFFFFFFFFFFFFFFULL`, `uint64_t`, `warpSize`, `>> 6`, `& 63`, shuffle loop from `warpSize >> 1` |
| `TRAP_02` | Triton `num_warps > 16` or `num_stages >= 3` copied from CUDA | `illegal num_warps` (>1024 threads under Wave64) or cache/compile failure (`KP25`) | Halve CUDA `num_warps` (legal set `{2, 4, 8, 16}`); cap `num_stages` to `{1, 2}` |
| `TRAP_03` | Unpadded power-of-two shared tile `buf[M][64\|128\|256]` or CUDA `ldmatrix` XOR formula | 32-bank WSM conflicts (15–40% slowdown) | Pad inner dim `128 -> 132` (+8 B) or use TileLang `swizzle_bytes=256` with `interleave4` weight layout |
| `TRAP_04` | Inline PTX (`cp.async`, `ldmatrix`, `mma.sync`, `lop3`) or complex template member kernels under `cucc` | Compile failure or slow scalar fallback | Translate under `#if defined(__MACA__) \|\| defined(__METAX__)` to `__builtin_mxc_load_global_async128` + `arrive_gvmcnt`, `__builtin_mxc_mma_16x16x16*`, `__builtin_mxc_byte_perm`; refactor to free functions |
| `TRAP_05` | Hardcoded NVIDIA SM grid constants (`108`, `132`, `216`, `264`, `78`) | Severe tail wave quantization (up to ~1.9× slower) (`KP23`) | Read `prop.multiProcessorCount` via `mcGetDeviceProperties`; for comm overlap use `k * (N_ap - N_comm)` |
| `TRAP_06` | `mcMalloc`/`cudaMalloc`/`torch.empty` buffer `>= 2 MB` left unzeroed before `atomicAdd` / Split-K accum | Passes `< 2 MB` unit tests, produces random NaNs in large-context production (`KP22`) | MXMACA only auto-zeroes allocations `< 2 MB`; always call `mcMemsetAsync` or `torch.zeros` |
| `TRAP_07` | TileLang `T.gemm` with `float16` accum or FlagTree `tl.dot` with `BLOCK_SIZE_M=8` | Compile error or backend ICE (`KP24`/`KP25`) | Force `float32` accumulator in TileLang `T.alloc_fragment`; enforce `BLOCK_M/N/K >= 16` (multiple of 16) in Triton `tl.dot`; avoid `T.serial` reductions |
| `TRAP_08` | Running H100 native FP8 path blindly on XCORE 1.0 (`xcore1000`) | Unsupported op or slow software fallback | Route `xcore1500` to native FP8 Tensor MMA; on `xcore1000` use INT8 W8A8 (`16x16x32i8`) for Prefill and W8A8/W4A8 (or branchless register FP8→BF16) for Decode |

## Additional Wave64 P2P & Triton Safety Rules
- **P2P AllReduce sync (`custom_all_reduce`)**: never assume 32-lane independent sliding-window signal publishing on Wave64. Have `threadIdx.x < world_size` in one wave issue `__threadfence_system()` + `atomicExch_system` + poll.
- **TileLang weight layout**: for `T.gemm` on MACA, prepack `B` to `[K/4, N, 4]` (`interleave4`) and annotate `coalesced_width=4` (`uint2`, 128 B per 16-lane subgroup) or `8` (`uint4`, 256 B).
- **FlagTree masked loads**: avoid repeated `tl.load` from the same base pointer with different masks; load a single superset and select with `tl.where`.
