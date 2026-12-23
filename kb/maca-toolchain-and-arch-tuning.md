---
id: maca-toolchain-and-arch-tuning
title: Hardware Constraint — MACA Toolchain, XCORE Generations & Runtime Env
backend: maca
tags: [maca, mxcc, xcore1000, xcore1500, fp8, w8a8, w4a8, triton, mcprofiler, mctracer, bsmcnt, ptx2cpp, env, graph]
---
# MACA Toolchain, XCORE Generations & Runtime Env

- **XCORE generation split & `mxcc` flags**:
  - XCORE 1.0 (`--offload-arch=xcore1000`, e.g. C500/C550) lacks native hardware FP8 Tensor instructions; use INT8 W8A8 (`__builtin_mxc_mma_16x16x32i8`), W4A8, or software FP8→BF16 decode feeding `16x16x16bf16` (mandatory FP32 accum).
  - XCORE 1.5 (`--offload-arch=xcore1500`, e.g. C600): public MXMACA intrinsics manuals do not list native FP8 MMA builtins and `vLLM-metax` still disables FP8 KV layout by default. Treat native FP8 MMA as **unverified until confirmed by a local Day-0 Probe**; default to BF16/FP16 (`16x16x16` with mandatory FP32 accum), software FP8→BF16 decode, or INT8 W8A8.
  - Always pass `-x maca --offload-arch=<target>` to `mxcc`. For static resource/MMA auditing use `-fgpu-rdc --dlink-asm` (officially bound to `-fgpu-rdc`), and tune register pressure with `--maxmregcount` / `--maxsregcount`.
- **`mx-smi` read-only exclusive-use gate** (no `EXCLUSIVE_PROCESS` switch exists):
  - Check all 4 read-only signals before timing: `misc --show-op-mode` (`0=Normal`, reject `1=Maintenance`), `--show-unavailable-reason`, `--show-process` (zero foreign PIDs), `sgpu --show-mode`, and `vm --show-vf`.
  - Never pass `-o` CSV to `--show-process` (`-o` only supports a 9-query whitelist). Never auto-run experimental `--kill-all-process` or mutate DPM/power limits.
- **Inline PTX & MACA intrinsics**: NVIDIA inline PTX does not execute on MACA. Translate PTX via `cu-bridge` `tools_src/ptx2cpp` guarded by `#ifdef USE_MACA`, and use MACA builtins such as `__builtin_mxc_arrive_bsmcnt(0)` for shared-memory barrier transaction arrival counting.
- **Mandatory runtime & Triton env vars**:
  - Always set `MACA_SMALL_PAGESIZE_ENABLE=1` and `MACA_DEVICE_ORDER=PCI_BUS_ID` (avoids default `FASTEST_FIRST` multi-GPU rank drift).
  - For Triton kernels on MACA, enable `TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1` and `TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1`.
  - Test `MACA_GRAPH_LAUNCH_MODE=1` with accuracy re-verification for launch-bound kernels.
- **Two-stage profiling & host/container hygiene**:
  - Run `mcTracer --ip 127.0.0.1` (required inside containers to avoid RPC timeouts) first to separate host launch gaps from device kernel execution, then run `mcProfiler perf_exec` from its install directory CWD so relative `config/` resolves.
  - Never enable `--single-pass` by default (C500 can report invalid derived duty percentages >100%) and validate duty metrics within `[0, 100]`.
  - Avoid default sGPU small-VRAM slices (claim full physical GPU or set explicit `--vram`/`--compute`) and ensure container `--shm-size` is sized for multi-GPU loading.
- **Local spec hygiene**: Never hardcode third-party datasheet TFLOPS/bandwidth guesses into kernel constants or repo files; calibrate locally via Day-0 micro-benchmarks and inject through `--arch-spec`.
- **Timing & L2 flush hygiene**: Before benchmarking, explicitly lock the driver pre-kernel L2 flush mode (`MACA_LAUNCH_MODE=1` when hot L2 is intended; cold mode verified separately) so Fast Eval and Full Eval cache semantics never mix. Size software cold-flush buffers to 2–4× the locally probed L2 capacity (do not blindly reuse CUDA's 256 MB buffer).
- **Bridge vs native timing check**: On real C500/C600 hardware, cross-check `cu-bridge` event timings against `mcpti`/`mcTracer` timestamps for microsecond (<15 µs) shapes, and verify SDMA/Blit cache-flush queues do not overlap timed compute kernels.
