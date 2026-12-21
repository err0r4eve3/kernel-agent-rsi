# DeepSeek Flash (FlashMLA / DSA) Slow-LLM Optimization Playbook

This playbook configures `kernel-agent-rsi` so a **very slow self-hosted OpenAI-compatible LLM** (e.g. 5–15 tok/s behind vLLM/SGLang) gets maximum verified speedup per LLM call on FlashMLA / FlashAttention / DSA sparse attention kernels.

## 1. Check Analytical Headroom First

```bash
./bin/kernel-agent-rsi bench attention-roofline \
  --file ./single_workload.json \
  --arch-spec ~/local/my-arch-spec.json
```

Use `regime` (`decode_memory`, `prefill_compute`, `launch_bound`) and `headroom_us` to choose targets before burning GPU or LLM budget.

## 2. Run Turnkey Slow-LLM Autonomous Loop

```bash
./bin/kernel-agent-rsi optimize \
  --config examples/flash_mla_playbook/optimize-config.slow-llm.json \
  --proposer openai \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model your-self-hosted-model \
  --allow-no-api-key \
  --stream \
  --chunk-timeout 180s \
  --prefetch 1 \
  --batch-size 2 \
  --arch-spec ~/local/my-arch-spec.json \
  --adapter-spec examples/maca_adapter/adapter-spec.json \
  --memory-root .karsi-memory \
  --kb-dir kb \
  --enable-auto-router
```

What this activates:
- **SSE sliding keepalive**: never drops slow multi-minute generations as long as tokens arrive within `--chunk-timeout`.
- **Single-turn compressed brief (`<= 3600 B`)**: prioritizes `CLOSED_REFUTED` guardrails, mixed-effects clues, bottleneck diagnosis, and bandit directive over long transcripts.
- **Surgical `edits` + `param_overrides` + `tune_space`**: 30–120 token diffs instead of full rewrites, plus zero-LLM-turn hardware-pruned multi-fidelity autotuning.
- **Async prefetch (`--prefetch 1`)**: overlaps slow LLM generation N+1 with isolated GPU evaluation N.
- **Per-case specialist portfolio + C++ router**: banks mixed-effects decode/prefill winners separately and emits `dispatch_router.h` via Rust `route_fit`.
- **Autonomous RSI loop**: periodically runs `dream -> gate (outside $HOME) -> apply` on L1 notes.
