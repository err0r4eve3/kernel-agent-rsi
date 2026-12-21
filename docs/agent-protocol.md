# Agent Protocol for Kernel Optimization

These rules keep an autonomous coding agent fast, disciplined, and safe inside `kernel-agent-rsi`.

## 1. Roles & Ownership

- **Single writer rule**: one agent owns a given GPU, candidate source tree, and `EXPERIMENTS.tsv`. Do not spawn parallel subagents that fight over the same GPU or overwrite the same ledger.
- **Human decides**: objective metric, compliance boundaries, evaluator relaxations, and final external submissions.
- **Agent executes**: dedup check, single-variable edit, static preflight, isolated paired benchmark, hardened oracle, ledger update, and freeze package.

## 2. Startup Recovery (Low Context)

On session start or after compaction, read only:
1. `AGENTS.md` (compliance and workflow boundaries)
2. `NOTES.md` (<= 40 lines: active parent, in-flight jobs, banked components, next targets)
3. `CANDIDATES.md` (keep >= 6 open/testing ideas)

Query `EXPERIMENTS.tsv` only by experiment ID or `kernel-agent-rsi closed-index`. Never dump full ledgers or generated kernel code into context.

## 3. Single-Variable Experiment Loop

1. **Deduplicate first**: run `kernel-agent-rsi closed-index EXPERIMENTS.tsv --case N --keyword <term> --closed-only` before writing code.
2. **Check physical headroom**: run `kernel-agent-rsi byte-floor` or an ablation upper bound. Do not chase gains below the launch floor.
3. **Edit one variable**: copy the explicit `--control` parent, make one isolated change, record the hypothesis (target case, mechanism, predicted effect) before running.
4. **Static preflight**: run `kernel-agent-rsi preflight candidate.py --policy policy.json` before touching a GPU.
5. **Isolated benchmark**: run `kernel-agent-rsi paired` in the background. Wait for completion notification — no `sleep` loops, no repeated polling.
6. **Act on `VERDICT.md`**:
   - `GAIN`: bank component; confirm the combined build directly against a fixed baseline (never sum individual percentages across runs).
   - `REGRESSION` / `INCORRECT`: log one row, revert or discard.
   - `INCONCLUSIVE`: record as undetected; do not claim a win and do not close the whole mechanism family. Increase pairs (e.g. 8 pairs for expected `< 2%` effects).
   - `NOISY` / `CHECK_MEASUREMENT`: fix measurement setup first; do not draw performance conclusions.
7. **Bounded Reflector loop**: on compile or correctness errors, feed only the concise error trace back and cap retries (e.g. 3 attempts) before switching strategy.
8. **Log & checkpoint**: append one validated row to `EXPERIMENTS.tsv`, run `kernel-agent-rsi ledger-lint`, and update `NOTES.md` only when state changes.

## 4. What Not to Do

- Do not load control and candidate kernels in the same timing process.
- Do not infer gains from `INCONCLUSIVE` results or same-source A/A runs.
- Do not accept a speedup faster than the physical byte floor without auditing for skipped reads.
- Do not relax evaluator checks to turn a red verdict green.
- Do not keep credentials, SSH passwords, or tokens inside prompts, logs, or committed files.
