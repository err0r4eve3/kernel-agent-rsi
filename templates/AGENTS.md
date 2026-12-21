# Project Kernel-Optimization Guidelines

Goal: achieve compliant, correct, and reproducible kernel speedups verified against an isolated Go + Rust evaluator (zero Python, zero CGO).

## Startup Order

1. Read `NOTES.md` (active parent, in-flight jobs, banked components, next targets).
2. Check `CANDIDATES.md` (keep >= 6 open ideas).
3. Query priced history via `kernel-agent-rsi memory closed-index` / `mixed-effects` / `recall`.

## Compliance Boundaries

- Pass `karsi-verify lint kernel candidate.cu --policy policy.json` (or `kernel-agent-rsi screen`) before touching a GPU.
- Always pass an explicit `--control` parent.
- Never fabricate native signatures or cold flush counts (`CHECK_MEASUREMENT` fails closed).
- Never relax correctness or measurement checks without explicit human approval.

## Experiment Rules

- One writer per GPU, source tree, and ledger (use `kernel-agent-rsi queue` with POSIX `flock` and optional host memory guard); never judge a host idle from GPU util = 0% alone.
- Calibrate local timing proxies against >= 3 known target pairwise deltas before filtering, and measure the 4-way physical ceiling (native copy, MMA-only, full op, launch floor).
- Profile bottleneck first via `kernel-agent-rsi profile --backend <ncu|nsys|mcprofiler|rocprofv3|custom> --arch-spec <spec.json>`.
- Check compile impact radius cheaply with `kernel-agent-rsi screen --compile-only` and skip byte-identical final MIR/disassembly (`canonical no-op`) before timing.
- One variable per candidate (never bundle two hypotheses); write the hypothesis before running and start `< 2%` micro-edits at `>= 8` pairs.
- Check relative error ratio (`cand_err / ctrl_err`) alongside `atol` and test random indices whenever adding adjacent-token reuse.
- Run `kernel-agent-rsi screen` in the background; read only `VERDICT.md` or summary JSON.
- `INCONCLUSIVE` means undetected (not a win, does not close a mechanism family).
- Verify combined builds directly against a fixed baseline; never sum single-step percentages.
- Append one row per experiment to `EXPERIMENTS.tsv` (and run `karsi-verify lint ledger EXPERIMENTS.tsv`) or archive via `--memory-root`.
- Run `kernel-agent-rsi leak-check .` before committing.
