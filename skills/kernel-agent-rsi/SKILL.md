---
name: kernel-agent-rsi
description: Evaluator-first workflow for agentic GPU kernel optimization. Use when running single-variable kernel experiments, setting up process-isolated paired cold benchmarks, profiling with ncu/nsys/mcprofiler/rocprofv3, auditing correctness checks with mutants, checking physical byte floors, or hardening an evaluation harness.
---

# kernel-agent-rsi

Deliver verified, compliant kernel speedups through a Go + Rust (zero-CGO, zero-Python) harness combining a fast single-variable funnel, official profiler bottleneck diagnosis, 3-layer provenance memory, and monotonic evaluator hardening.

## Startup

Read only:
- `AGENTS.md` (compliance boundaries and command entrypoints)
- `NOTES.md` (<= 40 lines: active parent, in-flight jobs, banked components, next targets)
- `CANDIDATES.md` (keep >= 6 open ideas)

Query past truth via `kernel-agent-rsi memory closed-index`, `kernel-agent-rsi memory mixed-effects`, or `kernel-agent-rsi memory recall` (never dump the entire ledger or full generated code into context).

## Experiment Loop

1. **Deduplicate & check mixed effects**:
   - `kernel-agent-rsi memory closed-index --root .karsi-memory --case N --keyword <term> --closed-only`
   - `kernel-agent-rsi memory mixed-effects --root .karsi-memory`
2. **Profile bottleneck first**:
   - `kernel-agent-rsi profile --backend <ncu|nsys|mcprofiler|rocprofv3|custom> --arch-spec <spec.json> [--parse-file <report>] --memory-root .karsi-memory`
   - Respect `coverage: "partial_upper_bound"` warnings and `mcprofiler_fixed_window_total_cycles` (never treat fixed-window `Total Cycles` as kernel duration).
3. **One variable**: copy the explicit `--control` parent, make one change, record hypothesis and predicted effect.
4. **Static preflight & impact radius**:
   - `kernel-agent-rsi lint kernel candidate.cu` (or `karsi-verify lint kernel candidate.cu --policy policy.json`)
   - `kernel-agent-rsi screen --compile-only --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec <spec.json>`
5. **Tiered isolated screen**:
   - `kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec <spec.json> --cache-file .karsi-cache.json --memory-root .karsi-memory [--allow-identical-cases N] [--fwer-comparisons M]`
   - Single-GPU serialized jobs use `kernel-agent-rsi queue enqueue/tick/drain/status`.
6. **Act on `VERDICT.md`**:
   - `GAIN`: bank component; re-measure the combined build directly against a fixed baseline (never sum single-step gains).
   - `REGRESSION` / `INCORRECT`: archive one episode and revert.
   - `INCONCLUSIVE`: undetected (not a win, never closes a mechanism family).
   - `NOISY` / `CHECK_MEASUREMENT`: fix the measurement setup (missing native signature, cold flush proof, GPU util) before drawing conclusions.
7. **Memory & RSI loop**:
   - Keep raw experiment/profile truth in L2 `episodes/`, write derived tips via `memory note` (gated by Rust `memlint`), keep L0 `index.md` compact (`memory l0`).
   - Run `rsi dream` -> `rsi gate` (outside `$HOME` with `no_memory` control arm) -> `rsi apply` / `rsi rollback`.
8. **Autonomous search, KB, diagnostics & RLVR export (v0.5)**:
   - Search hardware/Kernel-Zoo guidance via `kernel-agent-rsi kb search --dir kb --query "..."`.
   - Parse compiler spills and sanitizer hazards via `diag ptxas` / `diag sanitizer` and rank model bottlenecks via `bench amdahl`.
   - Run `optimize --strategy map-elites` (with Bounded Reflector) + `autotune` for decoupled parameter sweeps.
   - Export redacted RLVR/GRPO trajectories (preserving anti-hack negatives) via `memory export-rlvr`.
9. **Slow self-hosted LLM & FlashMLA/DSA loop (v0.6–v0.9)**:
   - Check analytical regime/headroom/waves/split-KV via `bench attention-roofline --file workload.json --arch-spec arch.json`.
   - Lint 64-lane wavefront portability (`KP11–KP14`) with `target_warp_size: 64` in policy JSON.
   - Build single-turn context via `brief` (<= 3.6 KB) or MCP `context_pack`, apply minimal edits via `patch` / MCP `apply_patch`, compress compiler stderr via `diag compiler`, compare register/smem/spill deltas via `diag resource-diff`, and classify correctness bugs via `diag numerical` (MCP: `diag_resource_diff`, `diag_numerical`).
   - Launch `optimize --config examples/flash_mla_playbook/optimize-config.slow-llm.json --stream --chunk-timeout 180s --disable-thinking-on-repair --enable-crossover --devices 0 --prefetch 1 --batch-size 2 --enable-auto-router` (uses APC prefix caching, non-blind repair error windows, IDW surrogate autotune, zero-LLM orthogonal crossover, per-case specialist banking, and C11/C++17 `dispatch_router.h` emission).

## Hard Rules

- One writer owns a given GPU, source tree, and ledger.
- Never load control and candidate modules in the same timing process.
- Never fabricate native signatures or cold `pre_call_flushes` (missing measurements must fail closed as `CHECK_MEASUREMENT`).
- Never relax evaluator thresholds or skip checks without explicit human approval.
- Run `karsi-verify selftest` and `kernel-agent-rsi leak-check .` before committing.
