---
id: maca-toolchain-and-arch-tuning
title: Hardware Constraint — MACA Toolchain, XCORE Generations & Runtime Env
backend: maca
tags: [maca, mxcc, xcore1000, xcore1500, fp8, w8a8, w4a8, triton, mcprofiler, mctracer, bsmcnt, ptx2cpp, env, graph]
card_type: technique-card
status: measured
verified: 2026-12-26
arch: [maca, xcore1500, c600]
when_guard: "backend == 'maca'"
wave_mode: wave64
boundary: "Do not assume identical MTreg/WSM limits across non-MACA chips or untested compiler major versions."
---

# MACA Toolchain, XCORE Generations & Runtime Env

- **XCORE generation split & `mxcc` flags**:
  - XCORE 1.0 (`--offload-arch=xcore1000`, e.g. C500/C550) lacks native hardware FP8 Tensor instructions; use INT8 W8A8 (`__builtin_mxc_mma_16x16x32i8`), W4A8, or software FP8→BF16 decode feeding `16x16x16bf16` (mandatory FP32 accum).
  - XCORE 1.5 (`--offload-arch=xcore1500`, e.g. C600): direct FP8/BF8 MMA builtins compile and run numerically, but execute slower than software FP8→BF16 decode feeding `16x16x16bf16` (mctlass reserves native direct FP8 routing for `xcore1600`). Prefer BF16/FP16 (`16x16x16` with mandatory FP32 accum), software FP8→BF16 decode (or fast per-call Layout-A→BF16 conversion + `mcblas` BF16 GEMM when memory budget allows transient weight buffer), or INT8 W8A8.
  - When probing device `peak_gflops` (`probe_1b_mma_ipc.cu`), **never** extrapolate from a 1-wave single-accumulator dependent chain (which measures ~8.4-cycle RAW latency and underestimates multi-pipeline AP peak by 4×); always measure 8-wave 4-independent-accumulator sustained throughput across all APs.
  - Always pass `-x maca --offload-arch=<target>` to `mxcc`. For static resource/MMA auditing use `-fgpu-rdc --dlink-asm -Xmaca-device-linker --verbose` (officially bound to `-fgpu-rdc`), or pass `-Rpass-analysis=kernel-resource-usage` directly to `mxcc` for per-kernel `MTregisters`/`STregisters`/spill/WSM reports, and tune register pressure with `--maxmregcount` / `--maxsregcount`. When rebuilding PyTorch `cu-bridge` extensions, **always** match the benchmark's `setup.py` `device_flags` (e.g. `-mllvm -metaxgpu-disable-bsm-offset=0 -mllvm -metaxgpu-force-global-saddr=1`) rather than bare `torch.utils.cpp_extension.load` defaults (which degraded identical C600 Soft-FP8 `oproj-T2048` source from `~4.87 ms` to `7.05 ms`, `~1.45x` slower), inject `"-resource-usage"` into `device_flags` during resource diagnostics, and load suffixless compiled campaign extension artifacts via `importlib.machinery.ExtensionFileLoader`.
  - **Raw FP8 in LDS consumer-dequant trap**: In multi-wave Wave64 Soft-FP8 GEMM tiles, storing raw packed FP8 bytes in LDS/WSM and unpacking inside every consumer wave's MMA loop multiplies `__builtin_mxc_byte_perm` + scale ALU work by the wave reuse factor and raises live `MTregisters`/spill pressure; prefer cooperative producer-side dequantization before LDS write unless paired measurements confirm otherwise.
- **`mx-smi` read-only exclusive-use gate** (no `EXCLUSIVE_PROCESS` switch exists):
  - Check all 4 read-only signals before timing: `misc --show-op-mode` (`0=Normal`, reject `1=Maintenance`), `--show-unavailable-reason`, `--show-process` (zero foreign PIDs), `sgpu --show-mode`, and `vm --show-vf`.
  - Never pass `-o` CSV to `--show-process` (`-o` only supports a 9-query whitelist). Never auto-run experimental `--kill-all-process` or mutate DPM/power limits.
- **Inline PTX & MACA intrinsics**: NVIDIA inline PTX does not execute on MACA. Translate PTX via `cu-bridge` `tools_src/ptx2cpp` guarded by `#ifdef USE_MACA`, and use MACA builtins such as `__builtin_mxc_arrive_bsmcnt(0)` for shared-memory barrier transaction arrival counting.
- **Runtime, page-table & Triton env vars**:
  - Always set `MACA_DEVICE_ORDER=PCI_BUS_ID` (avoids default `FASTEST_FIRST` multi-GPU rank drift).
  - Do **not** blindly set `MACA_SMALL_PAGESIZE_ENABLE=1` globally: on large-working-set (`>= 64 MiB`) dense GEMM or `1 GiB` D2D buffers, forcing 4 KB GPU page tables triggers cross-process TLB/page-coloring latency plateaus (or `SIGSEGV` on large allocations). Reserve `MACA_SMALL_PAGESIZE_ENABLE=1` strictly for fragmented small-allocation decode tests after paired A/B verification.
  - For Triton kernels on MACA, enable `TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1` and `TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1`, and size tile configs for `wave64` (`warp_size=64`) rather than reusing `wave32` small tiles.
  - Test `MACA_GRAPH_LAUNCH_MODE=1` with accuracy re-verification for launch-bound kernels.
  - When testing with offline/synthetic FP8 checkpoint fixtures, assert full-rank non-constant weights (`std(W) > 0`); constant rank-1 dummy weights (`W ≡ c`) collapse row outputs to zero-mean scalar walks (`cosine == 1.0`) and cause catastrophic cancellation false failures on row-wise relative-L2 gates.
- **Two-stage profiling & host/container hygiene**:
  - Run `mcTracer --ip 127.0.0.1` (required inside containers to avoid RPC timeouts) first to separate host launch gaps from device kernel execution, then run `mcProfiler perf_exec` from its install directory CWD so relative `config/` resolves.
  - Never enable `--single-pass` by default (C500 can report invalid derived duty percentages >100%) and validate duty metrics within `[0, 100]`.
  - Avoid default sGPU small-VRAM slices (claim full physical GPU or set explicit `--vram`/`--compute`) and ensure container `--shm-size` is sized for multi-GPU loading.
- **Local spec hygiene**: Never hardcode third-party datasheet TFLOPS/bandwidth guesses into kernel constants or repo files; calibrate locally via Day-0 micro-benchmarks and inject through `--arch-spec`.
- **Timing, DPM clock-drop & L2 flush hygiene**:
  - Before benchmarking, explicitly lock or warm the XCORE DPM clock state: inserting a host `torch.cuda.synchronize()` between a large `flush.zero_()` and timed Graph replay lets XCORE DPM drop toward idle clock levels and causes bimodal (+20%–45%) latency spikes across paired runs.
  - Size software cold-flush buffers to 2–8× the locally probed L2 capacity (e.g. 8–16 MiB for a 2 MiB L2; never blindly use a 256 MiB flush buffer), enqueue the L2 flush on the **same CUDA/MACA stream** immediately before `start.record()` without an intervening host synchronize, and run an uninterrupted warmup burst beforehand so DPM reaches top boost level.
  - When replacing seeded activation fixtures during calibration, copy into the original tensor allocation (`x.copy_(...)`) rather than reallocating a new tensor pointer so allocator alignment/bank mapping stays invariant (a fresh `x` allocation shifted identical C600 `oproj-T2048` runs from `~4.9 ms` to `5.7–6.1 ms`); because cross-process DPM/allocator spread spans `4.8–6.1 ms` and single-event timing adds `13.6–20.5 us` overhead over the `4.78–5.31 us` batched `MACA_LAUNCH_MODE=1` floor, only fresh-seed paired CUDA-Graph `T2` is authoritative.
- **Container CFS quota, NUMA & storage placement on C600 workstations**:
  - Containers on 256-thread dual-Hygon hosts frequently enforce a smaller CFS `cpu.max` quota (e.g. `30` cores, `250 GiB` RAM): cap build/search worker pools (`make -j`, `OMP_NUM_THREADS`) to the CFS quota rather than `os.cpu_count()`.
  - Respect NUMA locality: keep small reusable pinned PCIe Gen5 transfer buffers (`~25–29 GB/s` H2D, `~33–34 GB/s` D2H) on each GPU's local NUMA node (e.g. node 0 for GPU0, node 2 for GPU1), while binding large CPU staging buffers or exact vector indexes to memory-rich socket-1 nodes (`4,5` with first-touch + `MADV_HUGEPAGE`, `113.9 ns` local vs `338.2 ns` cross-socket).
  - Place `.karsi/` (`campaigns.db` WAL, `.karsi/memory`, compile build directories, and hot indexes) on container root `/` local NVMe (`~7.08 GiB/s` seq read, `~120K` 4K rand IOPS) — never on `/shared` LVM (`~646 MiB/s`, `~32.8K` IOPS) or NFS home mounts (`~169 MiB/s`, `~903` 4K rand-read IOPS, `17.7 ms`).
- **Bridge vs native timing check**: On real C500/C600 hardware, cross-check `cu-bridge` event timings against `mcpti`/`mcTracer` timestamps for microsecond (<15 µs) shapes, and verify SDMA/Blit cache-flush queues do not overlap timed compute kernels.
