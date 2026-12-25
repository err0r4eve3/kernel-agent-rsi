---
id: maca-xcore-occupancy-and-stalls
title: Hardware Constraint — XCORE Occupancy, dlink-asm Audit & STALL_001-007
backend: maca
tags: [maca, xcore, mtreg, streg, wsm, bsm, occupancy, mcprofiler, mctracer, stall, dlink-asm, shared_memeory_occupancy]
---
# XCORE Occupancy, `dlink-asm` Audit & `mcProfiler` Stall Tree

All chip-specific AP counts, peak FLOPS, HBM bandwidth, and L2 sizes must be probed locally and injected via `--arch-spec` — never hardcoded in kernels or public repos.

## 1. Register Wall (`mtreg` / `streg`) & WSM Residency Steps
- In `mxcc` / `mcProfiler`, vector registers are reported as `mtreg` (`MT`), scalar registers as `streg` (`ST`), and workgroup/block shared memory as `WSM`/`BSM` (32 banks × 4 B/bank).
- **Generic occupancy step boundaries (relative to AP thread slots)**:
  - `mtreg <= 64`: full-occupancy zone (ideal for single-pass register-cached RMSNorm/RoPE/elementwise kernels, 0 B WSM).
  - `mtreg 65..128`: ~50–87.5% occupancy zone (standard GEMM double-buffer with `WSM <= 32 KiB`/CTA when targeting 2 CTAs/AP).
  - `mtreg 129..256`: reduced occupancy zone (heavy fused MoE or wide-head FlashMLA Split-D; keep spill at 0 B).
  - `mtreg > 256`: **high-risk scratch spill zone** — prune tile size or clamp registers immediately.
- Note scalar register budget (`streg` per wave) drops inversely with resident wave count; always inspect both `MT` and `ST`.

## 2. Offline `mxcc --dlink-asm` & `cu-bridge -resource-usage` Static Audit
```sh
# Full device-link asm audit (checks MMA emission & .mtreg_count/.streg_count):
mxcc -x maca --offload-arch=<target> -O3 --generate-line-info \
  -fgpu-rdc --dlink-asm -Xmaca-device-linker --verbose \
  kernel.maca -o kernel_dlink.s 2> mxcc_resource.log

# Fast single-TU resource audit (reports stack frame, spill, MTregisters, STregisters, staticMaxWarps):
cu-bridge/bin/nvcc -x maca -c kernel.cu -o /tmp/res.o -resource-usage 2>&1 \
  | grep -E "Function properties|stack frame|MTregisters|staticMaxWarps"
# (Or pass -Rpass-analysis=kernel-resource-usage directly to mxcc.)
```
Check 4 items before queueing a GPU run:
1. Per-thread `MT` (`mtreg`) and per-wave `ST` (`streg`) against the step boundaries above (`MTregs <= 128` unlocks `staticMaxWarps` for 2 CTAs/AP when WSM fits; `129..256` caps at 1 CTA/AP).
2. `stack frame` / `scratch` / `spill stores` / `spill loads` bytes == `0`.
3. Native MMA instruction count in the main loop (`__builtin_mxc_mma_*`) to catch silent fallback to scalar/vector FMA.
4. Actual per-AP WSM capacity via local `probe_1a_props.cu` injected with `--arch-spec` (XCORE 1.5 variants can expose up to `128 KiB` WSM/AP instead of `64 KiB`, enabling larger Resident-A tiles).

## 3. Two-Stage Profiling & `STALL_001–STALL_007` Decision Tree
Run `mcTracer` timeline first (`--ip 127.0.0.1` inside containers) to isolate host launch gaps, then `mcProfiler perf_exec` (run from mcProfiler root dir so relative `config/` resolves). Note real JSON quirk: shared memory occupancy key is spelled `shared_memeory_occupancy`.

| ID | Symptom Trigger | Primary Action |
| --- | --- | --- |
| `STALL_001` | `host_launch_gap_us > 3.0` (with kernel `< 10 us`) or `gpu_idle_ratio > 0.15` | Enable `MACA_LAUNCH_MODE=1` (drops ~1 us L2 flush) / `MACA_GRAPH_LAUNCH_MODE=1`, or fuse adjacent `< 6 us` kernels |
| `STALL_002` | Active APs `< multiProcessorCount` or `dpc_computing_cycles_imbalance > 1.35` or tail quantization | Align Split-K / Split-KV or persistent Stream-K grid to runtime `multiProcessorCount` |
| `STALL_003` | `scratch_spill_bytes > 0` or `mtreg > 128` with low occupancy | Apply Split-D / WSM cooperative residency, or test `--maxrregcount` / `waves_per_eu` (revert on any new spill) |
| `STALL_004` | High `ISU long_scoreboard` stall (`> 35%`) with low memory BW & compute duty | Enforce Wave64 4×16 coalesced 128-bit loads, `interleave4` weight prepack, `async128` double buffer, and `panel2` L2 swizzle |
| `STALL_005` | High `l2_hit_pct` (`> 70%`) & low `l2c_duty_ratio` (`< 35%`), high `bsm_workgroup_memory_instructions` / bank conflict | Apply 256B XOR swizzle or `+4 fp16` (`+8 B`) stride padding (e.g. `128 -> 132`); test 512-thread CTA |
| `STALL_006` | Compute-bound AI with low `AP_MMA_Duty` (`< 35%`) or high `barrier` stall (`> 25%`) | Enforce native `16x16` MMA (FP32 accum) and magic dequant; use symmetric Wave ping-pong instead of TMA-style producer/consumer split |
| `STALL_007` | Overlapping comm inflates GEMM latency `> 25%` or small TP AllReduce `> 25 us` | Cap comm APs (`MCCL_FC_MAX_BLOCKS=16`) and realign GEMM grid to `k * (N_ap - N_comm)`; use P2P One-shot AllReduce+RMSNorm for small Decode tensors |

## 4. Profiling Without `mcProfiler` (Container Fallback: Static `dlink-asm` + Offline `__builtin_mxc_get_time()`)
When `mcProfiler` / `mxprof` is absent inside a container (only `mcTracer` + `mxcc` available), `mcTracer` / `torch.profiler` only give whole-kernel duration. Do **not** rely solely on slow, noisy whole-kernel `campaign_submit(purpose="ablate")` runs to guess memory vs compute bottlenecks:
1. **Static `.mtreg_count` & wait-distance audit**: compile the baseline kernel offline with `-fgpu-rdc --dlink-asm -Xmaca-device-linker --verbose` (or inspect `.mtreg_count` / `.streg_count` / `.share_memory_size` / `.private_memory_size` in the device ELF metadata) to verify exact CTA occupancy per AP and `arrive_gvmcnt(N)` / `arrive_bsmcnt(0)` wait distances.
2. **Offline cycle-split probe (`examples/maca_adapter/probes/probe_1d_phase_cycles.cu`)**: in a local scratch copy (never submitted to `campaign_submit`), record `__builtin_mxc_get_time()` on `blockIdx.x == 0 && threadIdx.x == 0` around `arrive_gvmcnt` (exposed HBM/L2 stall cycles), `arrive_bsmcnt` + `barrier_inst` (exposed WSM sync/bank-conflict cycles), dequant+MMA execution, and epilogue store. One 2-second local run yields noise-free cycle attribution immune to DPM clock drift.

## 5. Dense Soft-FP8 GEMM Structural Checklist on XCORE
- **2D CTA L2 Swizzling (`GROUP_M × GROUP_N`)**: XCORE L2 is small (typically a few MiB). Plain raster launch (`blockIdx.x` across all $M$ before incrementing `blockIdx.y`) keeps one $B$ panel hot in L2 but streams the entire $A$ weight matrix from HBM $N / \text{TileN}$ times. Group CTAs into 2D L2 tiles (e.g. `GROUP_M = 4..6` across concurrent APs) so both $A$ and $B$ working sets fit in L2 simultaneously, cutting HBM traffic by ~40%–50% with zero register cost.
- **Balanced Warp Partition (`2m × 4n` or `4m × 2n`) + Deep `gvmcnt` / Direct `ldg_b*_bsm`**:
  - A `1m × 8n` warp split (`256×32` per wave = `16×2` MMA tiles) forces every wave to read `16` $A$ fragments + `2` $B$ fragments (`18` loads/stage, `64` VGPRs just for `MMABuffer_A[16]`), inflating WSM read traffic 2× over `2m × 4n` (`8+4=12` fragments, `32` VGPRs for `MMABuffer_A[8]`).
  - When switching to `2m × 4n` or `4m × 2n`, preserve 4-stage prefetch depth (or stage $B$ directly from global memory into WSM via `__builtin_mxc_ldg_b128_bsm_predicator`, eliminating duplicate $B$ global loads across $M$-warps and freeing $B$ staging VGPRs); dropping $B$ from 4-stage to 2-stage with tight `arrive_gvmcnt` exposes ~450-cycle HBM latency and erases the layout gain.
