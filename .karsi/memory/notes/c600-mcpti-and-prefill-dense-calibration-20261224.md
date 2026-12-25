---
id: c600-mcpti-and-prefill-dense-calibration-20261224
verified: 2026-12-24
sources:
  - mxprof-install-and-baseline-profile-20261224
  - prefill-dense-c600-adapter-calibration-20261224
---
# C600-A MCPTI Hardware Counters and Prefill-Dense Adapter Calibration

- Container hardware counters without `mcProfiler` CLI: `libmcpti.so` + `libmcruntime.so` expose working `domain_c` (`active_warps`, `inst_executed`, `global_load/store`, `shared_ld/st_transactions`, `shared_ld/st_bank_conflict`) and `domain_g` (`fb_subp0/1_read/write_sectors`, `l2_subp0/1_total_read/write_sector_queries`). On driver 3.9.6 / MACA 3.8.x, `domain_a` fails with error 26 and `domain_b` `tensor_pipe_active_cycles_s0..s3` read 0; do not misread 0 there as zero MMA usage.
- On `oproj-T2048` fused Soft-FP8 GEMM, DRAM read traffic is ~58 MB/iter (9.5–13 GB/s, <3% of HBM ceiling) while L2 write sector queries reach 1.15B per 4 iters and `shared_ld/st_transactions` hit 22.1M / 26.3M (0 bank conflicts), proving an on-chip L2/WSM and VALU-issue bottleneck.
- Build and loading discipline: compiling identical Soft-FP8 C++ source via `torch.utils.cpp_extension.load` regresses latency from ~4.87 ms (`setup.py` `mxcc`/`cu-bridge` flags) to 7.05 ms (~1.45x slower); suffixless campaign extension binaries must be loaded via `importlib.machinery.ExtensionFileLoader`.
- Calibration stability: reallocating input tensor `x` shifts identical kernels from ~4.9 ms to 5.7–6.1 ms due to allocator alignment/bank coloring, so copy seeded inputs in-place (`x.copy_`). Single-seed eager quick speedups (e.g. `bring2` 1.277x) can invert on fresh-seed paired CUDA-Graph `T2` (0.867x); only fresh-seed paired Graph `T2` is authoritative.
