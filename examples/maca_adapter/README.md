# MACA Adapter & Profiler Template (Public CLI Only)

This directory provides a **compliant, vendor-neutral template** for running `kernel-agent-rsi` on a MACA accelerator using public CLI tools (`mxcc`, `mx-smi`, and `mcprofiler`).

No undisclosed hardware parameters, internal SDK headers, or confidential numbers are included in this repository.

## 1. Fill In Your Local `arch-spec.json` (Outside Git)

Copy `arch-spec.template.json` to a local path outside the repository (e.g. `~/local/my-arch-spec.json`) and populate values from your local device datasheet or micro-benchmarks. Missing/zero fields are explicitly reported by `profile` as `partial_upper_bound`.

## 2. Choose Direct, Sandboxed (`bwrap`), or Remote SSH Execution

- **Direct public CLI**: `adapter-spec.json` (`mxcc`, `mx-smi`, `{device_index}`).
- **Sandboxed (`bubblewrap`)**: `sandbox-bwrap.json` (adds `--unshare-net`, read-only root, writable cache dir, and `structured_errors: true`).
- **Remote GPU over SSH**: set `KARSI_SSH_HOST`, `KARSI_REMOTE_DIR`, `KARSI_REMOTE_SPEC`, and pass `--adapter-cmd '["./examples/maca_adapter/remote-ssh-worker.sh"]'`.

## 3. Lint for 64-Lane Wavefront Portability (`KP11–KP14`)

```bash
./target/release/karsi-verify lint kernel parent.cu --policy policy-warp64.json
```

Set `"language": "maca"` and `"target_warp_size": 64` in your policy JSON to flag hardcoded `0xffffffff` masks, `>> 5` / `& 31` lane arithmetic, shuffle offset `16` without `32` / `warpSize >> 1`, and divergent `__syncthreads()` before touching a GPU.

## 4. Verify Isolation & Environment Guard

```bash
./bin/kernel-agent-rsi screen \
  --control parent.cu \
  --candidate cand.cu \
  --cases 1,2,3 \
  --adapter-spec examples/maca_adapter/adapter-spec.json \
  --monitor mx-smi \
  --timing-mode cold
```

## 5. Capture or Parse `mcprofiler` Reports

```bash
# Offline zero-GPU analysis (emits fixed-window Total Cycles warning + stall-reason levers)
./bin/kernel-agent-rsi profile \
  --backend mcprofiler \
  --parse-file ./path/to/mcprofiler_output \
  --arch-spec ~/local/my-arch-spec.json \
  --memory-root .karsi-memory
```

## 6. Run Autonomous Slow-LLM Optimization

See [`examples/flash_mla_playbook/README.md`](../flash_mla_playbook/README.md) for connecting a slow self-hosted OpenAI-compatible SSE endpoint (`--stream --chunk-timeout 180s --prefetch 1 --batch-size 2 --disable-thinking-on-repair --enable-crossover --devices 0`).
