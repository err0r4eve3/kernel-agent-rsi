---
id: slow-llm-kernel-workflow
title: Workflow — Optimizing Kernels with Very Slow Self-Hosted LLMs
backend: generic
tags: [slow-llm, workflow, apc, sse, patch, autotune, surrogate, crossover, prefetch, bandit, router]
card_type: doc
status: validated
verified: 2026-12-26
---

# Slow Self-Hosted LLM Kernel Workflow

- **Use surgical edits, never full rewrites**: Emit `{edits:[{search,replace}]}` or `{param_overrides:{K:V}}` (30–120 tokens) instead of regenerating 600-line kernels. Saves 5–10x decode wall time per turn.
- **Exploit APC prefix caching**: Keep the static hardware/KB prefix and parent source ahead of the dynamic brief; monitor `prefix_cache_hit_pct` in telemetry.
- **Adaptive thinking budget**: Pass `--stream --chunk-timeout 180s --disable-thinking-on-repair` so slow 5–15 tok/s endpoints never time out and spend reasoning tokens on optimization hypotheses rather than syntax fixes.
- **Offload knob search to surrogate autotune**: Emit `tune_space:{params:{...}, strategy:"surrogate", max_trials:16}` so the harness prunes invalid `threads*regs`/`smem` configs via `ArchSpec`, explores via IDW surrogate, and promotes only top-K to fresh T2 (zero duplicate T2 re-run).
- **Harvest free orthogonal crossovers**: Keep `--enable-crossover` on so non-overlapping winning edits (`A ⊕ B`) from distinct mechanism families are automatically recombined and screened with zero extra LLM calls.
- **Parallelize across GPUs safely**: Pass `--devices 0,1,...` so grid/random T1 sweeps fan out with strict single-process-per-GPU isolation while keeping `--batch-size 2 --prefetch 1`.
