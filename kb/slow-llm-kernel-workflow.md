---
id: slow-llm-kernel-workflow
title: Workflow — Optimizing Kernels with Very Slow Self-Hosted LLMs
backend: generic
tags: [slow-llm, workflow, sse, patch, autotune, prefetch, bandit, router]
---
# Slow Self-Hosted LLM Kernel Workflow

- **Use surgical edits, never full rewrites**: Emit `{edits:[{search,replace}]}` or `{param_overrides:{K:V}}` (30–120 tokens) instead of regenerating 600-line kernels. Saves 5–10x decode wall time per turn.
- **Offload knob search to zero-LLM-turn autotune**: Emit one structural edit with `tune_space:{params:{...}, strategy:"coordinate", max_trials:12}` so the harness prunes invalid configs via `ArchSpec`, screens fast with T1, and promotes only top-K to fresh isolated T2.
- **Batch independent single-variable ideas**: Request 2–3 focused proposals per LLM turn (`--batch-size 2`) and enable `--prefetch 1` so slow LLM generation N+1 overlaps with GPU evaluation N.
- **Enable SSE sliding timeouts**: Pass `--stream --chunk-timeout 120s` so slow 5–15 tok/s endpoints never trip fixed proxy timeouts as long as tokens continue streaming.
- **Trust the compressed brief & repair digest**: Read `context_pack` (<= 3.6 KB) and `diag compiler` (<= 15 lines) instead of dumping raw compiler/profiler logs into context.
