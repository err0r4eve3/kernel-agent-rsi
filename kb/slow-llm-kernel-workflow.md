---
id: slow-llm-kernel-workflow
title: Workflow — Optimizing Kernels with Very Slow Self-Hosted LLMs
backend: generic
tags: [slow-llm, workflow, apc, sse, patch, autotune, surrogate, crossover, prefetch, bandit, router]
card_type: doc
status: measured
verified: 2026-12-26
---

# Slow Self-Hosted LLM Kernel Workflow

- **Use surgical edits, never full rewrites**: Emit `{edits:[{search,replace}]}` or `{param_overrides:{K:V}}` (30–120 tokens) instead of regenerating 600-line kernels. Saves 5–10x decode wall time per turn.
- **Exploit APC prefix caching**: Keep the static hardware/KB prefix and parent source ahead of the dynamic brief; monitor `prefix_cache_hit_pct` in telemetry.
- **Keep thinking always on (no `--disable-thinking-on-repair`)**: Disabling thinking is prohibited because accuracy and speedup collapse (`campaign audit` fails if `thinking_disabled > 0`). Keep `thinking` enabled (`high` or `medium`); only drop `reasoning_effort` to `medium` near deadline windows or after a `max_tokens` truncation without tool calls. Add a turn-1 minimal-runnable-edit instruction so models collect real `n_regs`/`n_spills` and per-shape timings immediately (cut `32,768`-token exhaustion from `5/6` to `1/6` on `glm-5.3` replay and raised `900s` `dsa` from `4.30x` to `20.61x`).
- **Offload knob search to surrogate autotune**: Emit `tune_space:{params:{...}, strategy:"surrogate", max_trials:16}` so the harness prunes invalid `threads*regs`/`smem` configs via `ArchSpec`, explores via IDW surrogate, and promotes only top-K to fresh T2 (zero duplicate T2 re-run).
- **Harvest free orthogonal crossovers**: Keep `--enable-crossover` on so non-overlapping winning edits (`A ⊕ B`) from distinct mechanism families are automatically recombined and screened with zero extra LLM calls.
- **Parallelize across GPUs safely via `campaign` service**: Pass `--devices 0,1,...` with strict single-process-per-GPU `flock` isolation; do NOT use deprecated `--prefetch 1` pipelining (it froze stale parents and contended on the GPU lock).
