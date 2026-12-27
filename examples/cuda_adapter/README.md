# Process-Isolated CUDA Adapter Example

The candidate file holds only the kernel and `launch_kernel()`. The framework owns everything that can decide a verdict.

| File | Owner | Role |
|---|---|---|
| `harness.cu` | framework | inputs, NaN poison, tolerance `1e-5`, reference comparison, oracle sample dump (`--oracle-out`), L2 flush, event timing |
| `reference_runner.cu` | framework | writes reference outputs to `{ref_out}` in its own process |
| `parent_kernel.cu` | candidate | scalar baseline |
| `candidate_vec4.cu` | candidate | `float4` loads/stores |
| `adapter-spec.json` | framework | `compile_cmd` links `harness.cu` + `{source}`; `harness_files` are hashed into every check cache key |

Contract the candidate must export:

```c
void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream);
```

Pipeline per binary: compile once (cache key has no `{case}`, so one binary serves all cases), check + compute-sanitizer once per case (cached by native signature), then timing processes reuse the cached check. A candidate whose binary equals the control's is rejected before any timing.

```bash
make -C examples/cuda_adapter            # builds build/reference_runner
./bin/kernel-agent-rsi screen \
  --control examples/cuda_adapter/parent_kernel.cu \
  --candidate examples/cuda_adapter/candidate_vec4.cu \
  --cases 1,2,3 \
  --adapter-spec examples/cuda_adapter/adapter-spec.json
```

Configure `"monitor": "nvidia-smi"` in `--config optimize-config.json` to gate on foreign compute processes (`--query-compute-apps`), not on utilization percent.
