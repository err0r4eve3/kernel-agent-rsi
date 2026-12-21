# Project Kernel-Optimization Guidelines

Goal: achieve compliant, correct, and reproducible kernel speedups verified against an isolated evaluator.

## Startup Order

1. Read `NOTES.md` (active parent, in-flight jobs, banked components, next targets).
2. Check `CANDIDATES.md` (keep >= 6 open ideas).
3. Query `EXPERIMENTS.tsv` only by experiment ID or `kernel-agent-rsi closed-index`.

## Compliance Boundaries

- Pass `karsi-verify lint kernel candidate.cu --policy policy.json` (or `kernel-agent-rsi screen`) before touching a GPU.
- Always pass an explicit `--control` parent.
- Never relax correctness or measurement checks without explicit human approval.

## Experiment Rules

- One writer per GPU, source tree, and ledger.
- One variable per candidate; write the hypothesis before running.
- Run `kernel-agent-rsi screen` (or `queue enqueue`) in the background; read only summary/verdict output.
- `INCONCLUSIVE` means undetected (not a win, does not close a mechanism family).
- Verify combined builds directly against a fixed baseline; never sum single-step percentages.
- Append one row per experiment to `EXPERIMENTS.tsv` and run `karsi-verify lint ledger EXPERIMENTS.tsv`.
- Run `kernel-agent-rsi leak-check .` before committing.
