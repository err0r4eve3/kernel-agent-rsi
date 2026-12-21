# Project Kernel-Optimization Guidelines

Goal: achieve compliant, correct, and reproducible kernel speedups verified against an isolated evaluator.

## Startup Order

1. Read `NOTES.md` (active parent, in-flight jobs, banked components, next targets).
2. Check `CANDIDATES.md` (keep >= 6 open ideas).
3. Query `EXPERIMENTS.tsv` only by experiment ID or `kernel-agent-rsi closed-index`.

## Compliance Boundaries

- Pass `kernel-agent-rsi preflight candidate.py --policy policy.json` before touching a GPU.
- Always pass an explicit `--control` parent.
- Never relax correctness or measurement checks without explicit human approval.

## Experiment Rules

- One writer per GPU, source tree, and ledger.
- One variable per candidate; write the hypothesis before running.
- Run `kernel-agent-rsi paired` in the background; read only `VERDICT.md`.
- `INCONCLUSIVE` means undetected (not a win, does not close a mechanism family).
- Verify combined builds directly against a fixed baseline; never sum single-step percentages.
- Append one row per experiment to `EXPERIMENTS.tsv` and run `kernel-agent-rsi ledger-lint`.
- Freeze deliverables with `kernel-agent-rsi freeze`.
