# MACA Adapter & Profiler Template (Public CLI Only)

This directory provides a **compliant, vendor-neutral template** for running `kernel-agent-rsi` on a MACA accelerator using public CLI tools (`mxcc`, `mx-smi`, and `mcprofiler`).

No undisclosed hardware parameters, internal SDK headers, or confidential numbers are included in this repository.

## 1. Fill In Your Local `arch-spec.json` (Outside Git)

Copy `arch-spec.template.json` to a local path outside the repository (e.g. `~/local/my-arch-spec.json`) and populate values from your local device datasheet or micro-benchmarks. Missing/zero fields are explicitly reported by `profile` as `partial_upper_bound`.

## 2. Verify Isolation & Environment Guard

```bash
./bin/kernel-agent-rsi screen \
  --control parent.cu \
  --candidate cand.cu \
  --cases 1,2,3 \
  --adapter-spec examples/maca_adapter/adapter-spec.json \
  --monitor mx-smi \
  --timing-mode cold
```

## 3. Capture or Parse `mcprofiler` Reports

```bash
# Offline zero-GPU analysis (emits fixed-window Total Cycles warning automatically)
./bin/kernel-agent-rsi profile \
  --backend mcprofiler \
  --parse-file ./path/to/mcprofiler_output \
  --arch-spec ~/local/my-arch-spec.json \
  --memory-root .karsi-memory
```

## 4. Run Autonomous Slow-LLM Optimization

See [`examples/flash_mla_playbook/README.md`](../flash_mla_playbook/README.md) for connecting a slow self-hosted OpenAI-compatible SSE endpoint (`--stream --chunk-timeout 120s --prefetch 1 --batch-size 2`).
