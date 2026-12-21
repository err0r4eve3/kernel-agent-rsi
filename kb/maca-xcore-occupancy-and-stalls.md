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

## 2. Offline `mxcc --dlink-asm` Static Resource Audit
```sh
mxcc -x maca --offload-arch=<target> -O3 --generate-line-info \
  -fgpu-rdc --dlink-asm -Xmaca-device-linker --verbose \
  kernel.maca -o kernel_dlink.s 2> mxcc_resource.log
```
Check 3 items before queueing a GPU run:
1. Per-thread `MT` (`mtreg`) and per-wave `ST` (`streg`) against the step boundaries above.
2. `scratch` / `spill` bytes == `0`.
3. Native MMA instruction count in the main loop (`__builtin_mxc_mma_*`) to catch silent fallback to scalar/vector FMA.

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
