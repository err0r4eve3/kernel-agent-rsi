# Zero-GPU Real-Compiler C Adapter

Compiles real native binaries with the host `cc` and runs the full T0 → T1 → T2 funnel without a GPU.

The candidate file holds only `kernel_run()`. The framework owns everything that can decide a verdict:

| File | Owner | Role |
|---|---|---|
| `harness.c` | framework | input generation, NaN poisoning, tolerance `1e-5`, reference comparison, oracle sample dump, timing loop |
| `reference.c` | framework | deterministic float32 reference generator |
| `control.c` | candidate | scalar baseline |
| `fast.c` | candidate | 4× unrolled |
| `broken.c` | candidate | drops the `sinf` term; rejected by the harness check |
| `adapter-spec.json` | framework | `compile_cmd` links `harness.c` + `{source}`; `harness_files` are hashed into every check cache key |

Run from any directory:

```bash
./bin/kernel-agent-rsi screen \
  --control examples/c_cpu_adapter/control.c \
  --candidate examples/c_cpu_adapter/fast.c \
  --cases 1,2 \
  --adapter-spec examples/c_cpu_adapter/adapter-spec.json
```

`{spec_dir}` expands to this directory, so the spec works from any working directory. `internal/funnel/c_adapter_test.go` runs this exact spec.
