# Official Public Profiler Integration (Zero Python / Zero CGO)

`kernel-agent-rsi profile` supports live process-group-isolated capture and offline zero-GPU parsing (`--parse-file`) for:

- `ncu` (NVIDIA Nsight Compute): `ncu --csv --page raw --units base` (also accepts `--page details` CSV exports).
- `nsys` (NVIDIA Nsight Systems): `nsys profile` + `nsys stats --report cuda_gpu_kern_sum --format csv`.
- `mcprofiler` (MetaX MACA mcProfiler): JSON/CSV report files or output directories (`--config`, `--output`). Automatically emits a fixed-window warning for `Total Cycles` / duty metrics derived from it.
- `rocprofv3` (AMD ROCm): `rocprofv3 --stats --kernel-trace --output-format csv`.
- `custom`: custom CLI template producing `{out_file}` JSON in `RawProfile` format.

Hardware specifications are always injected externally via `--arch-spec` (see `arch_generic_gpu.json` — strictly generic example values). Missing hardware or counter dimensions are explicitly reported with `coverage: "partial_upper_bound"` so occupancy tables never masquerade as complete.

Examples:

```bash
# Offline zero-GPU analysis + archive into L2 memory
./bin/kernel-agent-rsi profile \
  --backend ncu \
  --parse-file testdata/profilers/ncu_raw.csv \
  --arch-spec examples/profilers/arch_generic_gpu.json \
  --memory-root .karsi-memory

# Live capture on a CUDA host
./bin/kernel-agent-rsi profile \
  --backend ncu \
  --arch-spec my_gpu_arch.json \
  -- ./build/bench --case 6
```
