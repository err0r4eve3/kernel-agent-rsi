---
name: karsi-trajectory-rsi
description: Audit sealed campaign SQLite ledgers with `kernel-agent-rsi rsi audit-trajectory`, map agent trajectory bottlenecks to `L0->L4` framework fixes along `guard > lint > gate > prose`, and verify net framework gains via locked-budget R1 vs R2 campaigns. Use when evolving `kernel-agent-rsi` evaluator, linter, funnel, or search mechanics from historical agent trajectories. Do not use when acting as the inner kernel-writing agent inside an active campaign (use `kernel-agent-rsi` instead).
---

# Trajectory-Driven Framework RSI

Evolve the `kernel-agent-rsi` engine from real campaign ledgers rather than guessing prompt tweaks. Fix structural evaluator, linter, and harness bottlenecks first (`guard > lint > gate > prose`), then measure net framework contribution under an identical search budget.

## 1. Read-Only Trajectory Triage

Never mutate or run write-mode migrations against sealed baseline ledgers. `audit-trajectory` opens SQLite files via `store.OpenReadOnly` (`mode=ro`, `query_only=ON`) and accepts a single `.db`, comma-separated paths, or a directory tree:

```bash
./bin/kernel-agent-rsi rsi audit-trajectory --db scratch/<round-dir>/campaigns --format md
./bin/kernel-agent-rsi rsi audit-trajectory --db campaigns.db --campaign <id> --format json --out scratch/<date>-rsi/audit.json
```

Combine with `kernel-agent-rsi rsi rubrics --db campaigns.db --campaign <id>` when inspecting agent operational habits (such as repeated failed repairs on the same `(parent_sha, family)` or missing stage ablations).

## 2. Routing Signals to `L0->L4` Owners (`guard > lint > gate > prose`)

Respect `docs/arch-contract.json` canonical owners when turning audit actions into code changes:

| Audit Category | Layer | Canonical Owner | Structural Fix Pattern |
|---|---|---|---|
| `t0-false-positive` | `lint` | `crates/karsi-core/src/lint.rs` | Tighten lexical context (e.g., distinguish Python `IDENT: tl.constexpr = ...` type annotations from `obj.attr = ...` monkeypatching) and add historical regression cases. |
| `t0-repeated-collision` | `guard` | `internal/search`, `internal/verify` | Surface target-specific hard constraints (e.g., non-CUDA PTX ban, private launcher ban) in `campaign_start` first-screen `t0_redlines`. |
| `quick-score-gate-gap` | `gate` | `internal/search` | Run the same quantile/oracle and corner checks inside `purpose="quick"` and `campaign_sweep` so defective kernels fail in seconds before `score` promotion. |
| `agent-stall-gap` | `guard` | `internal/proc`, `internal/search` | Inspect `sessions/` around the reported `prev -> next` gap; forbid ad-hoc probe scripts or custom driver launchers (`HIPLauncher.run` / `ck.run`) that hang outside worker timeouts. |
| `heavy-t2-score-cost` | `gate` | `internal/funnel`, `internal/adapter` | Reuse resident `(source_sha256, case, seed)` precheck caches and restrict T2 `topUpT2` pairing to `INCONCLUSIVE`/`NOISY` cases instead of re-flushing L2 across all converged shapes. |
| `per-shape-regression-or-synthesis` | `guard` | `internal/search` | Surface `regressed_cases` / `lagging_cases` in `campaign_next`, and synthesize per-bucket routers directly from ledger `CaseLatenciesUs` (zero re-measurement of historical nodes) before `campaign_finish`. |
| `confirm-case1-attribution-bias` / `adapter-stderr-noise` | `gate` | `internal/adapter` | Report exact failing `case` IDs in batch `check-multi` and strip profiler chatter (`USDT` / `SyncActivityProfilerHandler`) before truncating diagnostics. |
| `confirm-near-tie-flip` | `gate` | `internal/adapter`, `skills/kernel-agent-rsi` | Never relax integer equality tolerances for cross-boundary or distinct-weight mismatches; select `top-k` monotonically on raw pre-`exp` logits and disambiguate only bit-identical (`IEEE-754 ==`) reference ties, while hard-blocking `NOT_CONFIRMED` exports. |
| `in-loop-optimism-drift` | `gate` | `internal/funnel`, `internal/adapter` | Align pure-kernel `gpu_event_us` stream timing with the external judge and account for small-shape driver queue floors (e.g., WSL2 `<20 us` jitter). |

Only add `prose` guidance to `skills/kernel-agent-rsi/SKILL.md` when a rule cannot be enforced mechanically in Rust/Go without rejecting valid kernels.

## 3. Locked-Budget R1 -> R2 Verification Protocol

1. **Pre-commit engine gates**: pass `make test`, `make test-race`, and `make check` (`arch_lint.sh`, `real_boundary_audit.sh`, `karsi-verify leak-check .`).
2. **Re-run `audit-trajectory` on R1 ledgers**: confirm any newly added detector triggers on the real historical failure and stays silent on clean ledgers.
3. **Locked-budget R2 blind run**:
   - Same GPU host, same search model, same `--max-submissions` quota, starting strictly from unmodified `reference` source (zero access to sealed baseline winners).
   - Export only `CONFIRMED` campaigns (`NOT_CONFIRMED` falls back to reference).
   - Judge R2 against both `reference` and R1 / sealed baseline in the same external ABBA session, reporting geomean speedup, **worst single-shape H2H ratio**, confirmation rate, and total GPU / wall-clock cost.
