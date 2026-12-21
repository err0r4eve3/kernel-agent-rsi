---
name: kernel-agent-rsi
description: Evaluator-first workflow for agentic GPU kernel optimization. Use when running single-variable kernel experiments, setting up process-isolated paired cold benchmarks, auditing correctness checks with mutants, checking physical byte floors, or hardening an evaluation harness.
---

# kernel-agent-rsi

Deliver verified, compliant kernel speedups through two loops: a fast single-variable experiment funnel and a monotonic evaluator-hardening loop.

## Startup

Read only:
- `AGENTS.md` (compliance boundaries and command entrypoints)
- `NOTES.md` (<= 40 lines: active parent, in-flight jobs, banked components, next targets)
- `CANDIDATES.md` (keep >= 6 open ideas)

Query `EXPERIMENTS.tsv` via `kernel-agent-rsi closed-index` or grep a single experiment ID. Never dump the entire ledger or full generated code into context.

## Experiment Loop

1. **Deduplicate**: `kernel-agent-rsi closed-index EXPERIMENTS.tsv --case N --keyword <term> --closed-only`.
2. **Check headroom**: compare ablation upper bound or `kernel-agent-rsi byte-floor` against the target gain before editing.
3. **One variable**: copy the explicit `--control` parent, make one change, record hypothesis and predicted effect.
4. **Static preflight**: `kernel-agent-rsi preflight candidate.py --policy policy.json` (AST-only, never imports candidate).
4b. **Optional budget gate**: use `EliteArchiveContext` to keep skipped/failed steps out of prompts, `ConformalRiskCalibrator` (`kernel-agent-rsi calibrate-crc`) for CRC thresholds (respecting `m >= ceil(1/alpha) - 1`), `ShapeEarlyStopper` on shared dynamic shapes, `fit_router` for dispatch tables, and `BettingEProcessMonitor` (`kernel-agent-rsi monitor-loss`) for drift alarms.
5. **Isolated paired run**: `kernel-agent-rsi paired --adapter adapter.py --control parent.py --candidate cand.py --cases N --output-dir out/`. Run in the background and wait for completion notification (no sleep-poll loops).
6. **Act on `VERDICT.md`**:
   - `GAIN`: bank component; re-measure the combined build directly against a fixed baseline.
   - `REGRESSION` / `INCORRECT`: log one row and discard/revert.
   - `INCONCLUSIVE`: undetected (not a win, does not close the mechanism family); increase pairs (e.g. 8 pairs for `< 2%` effects).
   - `NOISY` / `CHECK_MEASUREMENT`: fix the measurement setup before drawing performance conclusions.
7. **Bounded Reflector**: on compile or correctness errors, feed only the concise trace back and cap retries (3 attempts) before switching strategy.
8. **Log & verify**: append one row to `EXPERIMENTS.tsv`, run `kernel-agent-rsi ledger-lint`, and update `NOTES.md` only when state changes.

## Hard Rules

- One writer owns a given GPU, source tree, and ledger.
- Never load control and candidate modules in the same timing process.
- Never relax evaluator thresholds or skip checks without explicit human approval.
- Never put credentials, SSH passwords, or tokens in prompts, logs, or committed files.
- Before claiming a speedup on attention/reduction kernels, run multi-scale input-dependence probes, `NaN`-poisoned same-address checks, and `kernel-agent-rsi oracle-selftest`.

## v0.3 Go + Rust Core (Zero Python), 3-Layer Memory & RSI-Lint

- Run `karsi-verify selftest` after updating oracle, lint, or verdict rules (verifies Variant Zoo legal 100% pass / illegal 100% kill and `KP01–KP08`, `ML01–ML10`, `LL01–LL05`).
- Run `kernel-agent-rsi leak-check .` before committing (native Rust scanner, 0 hits required).
- Prefer `kernel-agent-rsi screen` (`T0 lexer lint -> T1 cached + ShapeEarlyStopper -> T2 fresh isolated ABBA/BAAB`, optional `--fwer-comparisons` and `--adapter-spec`) and `kernel-agent-rsi queue` (single-GPU FIFO `flock`) when iterating fast.
- Store raw experiment truth in L2 `episodes/` (`memory append` / automatic via `screen --memory-root`), write derived tips to L1 `notes/` (`memory note`, gated by Rust `memlint`), keep L0 `index.md` compact (`memory l0`), and query via `memory recall` to retrieve verbatim L2 excerpts.
- Run `rsi dream` -> `rsi gate` (outside `$HOME` with `no_memory` control arm) -> `rsi apply` / `rsi rollback` for memory or rule updates; promote any prose rule that fails twice up the ladder (`prose -> gate -> lint -> guard`).
