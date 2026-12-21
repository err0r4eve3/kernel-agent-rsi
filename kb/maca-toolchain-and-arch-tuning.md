---
id: maca-toolchain-and-arch-tuning
title: Hardware Constraint — MACA Toolchain, XCORE Generations & Runtime Env
backend: maca
tags: [maca, mxcc, xcore1000, xcore1500, fp8, w8a8, w4a8, triton, mcprofiler, mctracer, bsmcnt, ptx2cpp, env, graph]
---
# MACA Toolchain, XCORE Generations & Runtime Env

- **XCORE generation split & `mxcc` flags**:
  - XCORE 1.0 (`--offload-arch=xcore1000`, e.g. C500/C550) lacks native hardware FP8 Tensor instructions; use W8A8 INT8 or W4A8 rather than FP8 weights/KV cache.
  - XCORE 1.5 (`--offload-arch=xcore1500`, e.g. C600) adds native hardware FP8 Tensor and transpose ops.
  - Always pass `-x maca --offload-arch=<target>` to `mxcc` so backend instruction-scheduling passes activate.
- **Inline PTX & MACA intrinsics**: NVIDIA inline PTX does not execute on MACA. Translate PTX via `cu-bridge` `tools_src/ptx2cpp` guarded by `#ifdef USE_MACA`, and use MACA builtins such as `__builtin_mxc_arrive_bsmcnt(0)` for shared-memory barrier transaction arrival counting.
- **Mandatory runtime & Triton env vars**:
  - Always set `MACA_SMALL_PAGESIZE_ENABLE=1` and `MACA_DEVICE_ORDER=PCI_BUS_ID` (avoids default `FASTEST_FIRST` multi-GPU rank drift).
  - For Triton kernels on MACA, enable `TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1` and `TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1`.
  - Test `MACA_GRAPH_LAUNCH_MODE=1` with accuracy re-verification for launch-bound kernels.
- **Two-stage profiling & host/container hygiene**:
  - Use `mcTracer` timeline first to separate host launch gaps from device kernel execution, then `mcProfiler` (`perf_exec`) for HBM/L2/LDS/scheduler counters (watching fixed-window `Total Cycles` caveats).
  - Avoid default sGPU small-VRAM slices (claim full physical GPU or set explicit `--vram`/`--compute`) and ensure container `--shm-size` is sized for multi-GPU loading.
- **Local spec hygiene**: Never hardcode third-party datasheet TFLOPS/bandwidth guesses into kernel constants or repo files; calibrate locally via Day-0 micro-benchmarks and inject through `--arch-spec`.
