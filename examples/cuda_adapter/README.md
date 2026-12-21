# Process-Isolated CUDA Adapter Example (Zero Python)

`adapter-spec.json` wires `kernel-agent-rsi adapter-cmd` to a compiled CUDA binary:

- `compile_cmd`: compiles `{source}` into an isolated per-source `{cache_dir}/kernel_case_{case}` binary; its SHA-256 becomes `native_signature`.
- `reference_cmd`: runs in its own OS process group to write reference outputs to `{ref_out}` (never shares memory or CUDA context with the candidate).
- `check_cmd`: runs `{artifact}` in a fresh subprocess against `{ref_out}` (must call `cudaDeviceSynchronize()` and exit 0 only on exact tolerance match).
- `bench_cmd`: runs `{artifact}` in a fresh subprocess after L2 cache flush (`{flush_bytes}`) and prints `{"samples_us": [...], "pre_call_flushes": N}` (in `cold` mode without `flush_cmd`, `pre_call_flushes` must be explicitly reported or Rust `verdict` fails closed with `CHECK_MEASUREMENT`).
- `compile_cmd`: must produce `{artifact}` on disk; missing artifacts return an error instead of falling back to a synthetic signature.
- Optional host guard: set `"min_free_mem_mb"` and `"max_runnable_procs"` to block compile/bench starts before host OOM occurs while GPU utilization reads 0%.

Run with:

```bash
./bin/kernel-agent-rsi screen \
  --control path/to/parent.cu \
  --candidate path/to/cand.cu \
  --cases 1,2,3 \
  --adapter-spec examples/cuda_adapter/adapter-spec.json \
  --cache-file .karsi-cache.json \
  --memory-root .karsi-memory
```
