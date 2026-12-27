# Declarative Multi-Ecosystem Adapter Specs (Zero Python in Core)

`kernel-agent-rsi` keeps its Go control plane and Rust verification core completely Python-free. To plug external GPU ecosystems (ROCm/HIP, Triton, KernelBench-Verified, FlashInfer-Bench, Modal, or Fal), point `--adapter-spec` at one of these JSON templates:

- `rocm-hip.json` — native `hipcc` compilation and execution
- `triton-bridge.json` — isolated external Triton runner (`TRITON_CACHE_DIR={cache_dir}`)
- `kernelbench-bridge.json` — external KernelBench-Verified evaluator wrapper
- `flashinfer-bridge.json` — external FlashInfer-Bench trace evaluator wrapper (import workloads with `kernel-agent-rsi bench flashinfer-import`)

Every `bench_cmd` receives `--timing-mode {timing_mode}`: flush before each sample in `cold` mode and never in `warm` mode. Every `bench_cmd` in `cold` mode must return `{"samples_us":[...],"pre_call_flushes":N}` (or configure `flush_cmd`) so the verifier rejects unverified cold labels with `CHECK_MEASUREMENT`.
