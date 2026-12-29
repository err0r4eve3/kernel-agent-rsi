# MACA Adapter & Profiler Template (Public CLI Only)

This directory provides a **compliant, vendor-neutral template** for running `kernel-agent-rsi` on a MACA accelerator using public CLI tools (`mxcc`, `mx-smi`, and `mcprofiler`).

No undisclosed hardware parameters, internal SDK headers, or confidential numbers are included in this repository.

## 1. Fill In Your Local `arch-spec.json` (Outside Git)

Copy `arch-spec.template.json` to a local path outside the repository (e.g. `~/local/my-arch-spec.json`) and populate values from your local device datasheet or micro-benchmarks. Missing/zero fields are explicitly reported by `profile` as `partial_upper_bound`.

## 2. Choose Direct, Sandboxed (`bwrap`), or Remote SSH Execution

- **Direct public CLI**: `adapter-spec.json` (`mxcc`, `mx-smi`, `{device_index}`).
- **Sandboxed (`bubblewrap`)**: `sandbox-bwrap.json` (adds `--unshare-net`, read-only root, writable cache dir, and `structured_errors: true`).
- **Remote GPU over SSH**: set `KARSI_SSH_HOST`, `KARSI_REMOTE_DIR`, `KARSI_REMOTE_SPEC`, and pass `--adapter-cmd '["./examples/maca_adapter/remote-ssh-worker.sh"]'`.
- **Architecture target & runtime env defaults**: Templates default to `-x maca --offload-arch=xcore1500` for C600 (XCORE 1.5, native FP8). On C500/C550 (XCORE 1.0), switch to `--offload-arch=xcore1000` and use W8A8/W4A8 instead of FP8. Four runtime env vars are pre-populated in `isolate_env`: `MACA_SMALL_PAGESIZE_ENABLE=1`, `MACA_DEVICE_ORDER=PCI_BUS_ID`, `TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1`, and `TRITON_ENABLE_MACA_CHAIN_DOT_OPT=1`. For launch-bound kernels, optionally test `MACA_GRAPH_LAUNCH_MODE=1` and re-verify numerical accuracy.

## 3. Lint for 64-Lane Wavefront Portability (`KP11–KP14`)

```bash
./target/release/karsi-verify lint kernel parent.cu --policy templates/policy.json
```

Set `"language": "maca"` and `"target_warp_size": 64` in your policy JSON to flag hardcoded `0xffffffff` masks, `>> 5` / `& 31` lane arithmetic, shuffle offset `16` without `32` / `warpSize >> 1`, and divergent `__syncthreads()` before touching a GPU.

## 4. Verify Isolation & Environment Guard

```bash
./bin/kernel-agent-rsi screen \
  --control parent.cu \
  --candidate cand.cu \
  --cases 1,2,3 \
  --adapter-spec examples/maca_adapter/adapter-spec.json
```

Pass `--config optimize-config.json` with `"monitor": "mx-smi"` and `"timing_mode": "cold"` for host-isolated cold benchmarking.

## 5. Capture or Parse `mcprofiler` Reports

Profile in two stages: first inspect the `mcTracer` timeline to separate host launch gaps from device kernel execution, then run `mcProfiler` (`perf_exec`) for HBM/L2/LDS/scheduler counters.

```bash
# Offline zero-GPU analysis (emits fixed-window Total Cycles warning + stall-reason levers)
./bin/kernel-agent-rsi profile \
  --backend mcprofiler \
  --parse-file ./path/to/mcprofiler_output \
  --arch-spec ~/local/my-arch-spec.json \
  --memory-root .karsi/memory
```

## 6. Optional Warm Graph Replay (`launch_bound` Only)

For small `launch_bound` shapes measured under `--timing-mode warm`, configure `bench_graph_cmd` (or `bench_graph_multi_cmd`), `graph_replay_reps` (default `20`), and `graph_replay_cases` (optional case ID allowlist) in your adapter spec. The runner injects `{graph_reps}` and sets `graph_replay: true` in `MeasureResult`. **Cold mode strictly ignores `bench_graph_cmd`** so L2/page-table cold costs are never masked.

## 7. Run Autonomous Slow-LLM Optimization

See [`examples/flash_mla_playbook/README.md`](../flash_mla_playbook/README.md) for starting and running external-agent optimization campaigns (`kernel-agent-rsi campaign start` / `campaign run`).

## 8. Day-0 Hardware Micro-Benchmark Probes (`probes/`)

Before writing or tuning kernels on a new C500/C600 node, compile and run the three public-API probes to populate your local `arch-spec.json` outside git:

```bash
# Probe 1A: topology, warp size, regs/AP, WSM, L2, and clock
mxcc -x maca -O3 --offload-arch=xcore1500 examples/maca_adapter/probes/probe_1a_props.cu -o probe_1a && ./probe_1a

# Probe 1B: 16x16x16 FP16 MMA cycles + dlink-asm register/spill report
mxcc -x maca -O3 --offload-arch=xcore1500 -fgpu-rdc --dlink-asm -Xmaca-device-linker --verbose \
  examples/maca_adapter/probes/probe_1b_mma_ipc.cu -o probe_1b 2> probe_1b_res.log && ./probe_1b

# Probe 1C: verified single-thread 1M-step pointer-chasing latency (4 KiB VL1, 2 MiB L2, 256 MiB HBM)
mxcc -x maca -O3 --offload-arch=xcore1500 examples/maca_adapter/probes/probe_1c_mem_latency.cu -o probe_1c
./probe_1c 4096 && ./probe_1c 65536 && ./probe_1c 2097152 && ./probe_1c 268435456
```

Switch `--offload-arch=xcore1500` to `--offload-arch=xcore1000` on C500/C550 nodes.

## 9. C600 `prefill_dense` Tiered Adapter & Responses Template

- `adapter-spec.c600-prefill-dense.json` + `c600_prefill_dense_adapter.py` (shares `c600_host.py` with the MoE bridge; no third-party packages): bridge exposing `inspect`, `compile` (with `-Rpass-analysis=kernel-resource-usage` / `cu-bridge -resource-usage` resource summary extraction and secret stripping), `safetensors` TP4-rank-0 slice verification, root-anchor 64-row BF16 drift gate (`relative_l2 <= 0.003`, `cosine >= 0.9999`), and two-turn `probe-session` resume check. Default quick smoke IDs `(4, 2, 7)` cover all three Soft-FP8 routes (`byteperm`, `bring2`, `qkv_native`) before full 21-case ABBA scoring.
- `provider.responses.template.toml`: redacted LiteLLM `/v1/responses` template with `[shell_environment_policy]` credential exclusions. Replace `<LITELLM_GATEWAY_HOST>` and `<MODEL_ID>` locally only.

## 10. C600 `prefill_moe` Tiered Adapter & Multi-Role Staging

- `adapter-spec.c600-prefill-moe.json` + `c600_prefill_moe_adapter.py` (shares `c600_host.py`): bridge for 10-batch Soft-FP8 routed Prefill MoE (`B=512..8192`) with smoke screening IDs `(1, 3, 4, 10)` (`B=512, 1536, 2048, 8192`), local dispatch legality checks (`check_dispatch_legality`), role-scoped rebuild planning (`plan_rebuild_roles`, rebuilding all roles when `common/` changes), isolated `SOURCES.json` bytes+SHA-256 staging (`stage_native_manifest`), multi-line `cu-bridge -resource-usage` parsing with `two_cta_eligible` tagging, and poisoned CUDA Graph bitwise QA validation (`verify_moe_qa_report`).

## 11. Three-Mode Polymorphic Bridge, Wave64 Policies & Dual-Track Skeletons

- `c600_polymorphic_bridge.py` + `benchmark_manifest.template.json`: adapts `python_dir`, `cpp_extension` (`setup.py` `.so` + `ExtensionFileLoader`), and `json_trace` suites through one manifest (`inspect | compile | check-multi | bench-single | bench-multi | profile`). Copy the template, fill it in, put its path after `--manifest` in a copy of `adapter-spec.c600-polymorphic.json`, and pass that copy as `--adapter-spec`. The reference always comes from `reference_module` (or `module_path`) in the manifest; a manifest without one is rejected, because a candidate must not judge itself. `judge_sha256` pins the reference module, the trace and any helper file they load (`shasum -a 256 <file>`); every action refuses a file that differs.
- `policy-warp64.json`: default Wave64 policy for T0 linting (`KP11–KP14`, `KP22–KP26`, `KP29–KP34`).
- `policy-native-cpp-maca.json` (plus `examples/adapters/policy-native-cpp-{cuda,hip}.json`): opt-in `allow_native_cpp_extension: true` policies that permit `torch.utils.cpp_extension.load_inline` while still recursively linting embedded C++/CUDA/HIP/MACA sources and enforcing `KP35` safe compiler flags and resource dumps (`-Xptxas=-v`, `-Rpass-analysis=kernel-resource-usage`, `--dlink-asm`).
- `skeletons/`: 4 dual-track C600 primitive pairs (FlagTree-Triton `.py` + MACA C++ `.cu` with `async128 + 16x16x16bf16`): `mla_656b_*`, `dsa_64lane_*`, `softfp8_gemm_moe_*`, and `norm_gdn_mtp_*`. All 8 files pass `./target/release/karsi-verify lint kernel <file> --policy examples/maca_adapter/policy-warp64.json` with 0 errors.
