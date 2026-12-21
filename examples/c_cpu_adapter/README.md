# Zero-GPU Real-Compiler C Adapter

Compiles and runs real native binaries with the host `cc` compiler — useful for verifying compile caching, SHA-256 binary signatures, `NaN` output poisoning, `check_cmd` stderr diagnostics, and T0->T1->T2 paired cold benchmarking without a GPU.

Files:
- `reference.c` — deterministic float32 reference generator
- `control.c` — scalar baseline (`--mode check|bench`)
- `fast.c` — 4x unrolled candidate (`--mode check|bench`)
- `broken.c` — deliberately incorrect kernel returning max-abs-error diagnostics to stderr
- `adapter-spec.json` — declarative `adapter-cmd` spec (invoked in `internal/funnel/c_adapter_test.go`)
