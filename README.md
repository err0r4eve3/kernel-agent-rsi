# kernel-agent-rsi

**English** | [简体中文](README.zh-CN.md)

An evaluator-first harness for agentic GPU kernel optimization. Instead of trusting naive tolerance checks and single-process timings, it wraps the search loop in two strict layers: process-isolated paired cold benchmarks with 7-state verdicts, and a mutation-hardened correctness oracle that catches skipped reads, stale caches, and low-scale illusions before any gain is claimed.

Core package uses **Python 3.10+ stdlib only** — zero required dependencies, runnable in CI or on a laptop with no GPU.

```mermaid
flowchart TB
  subgraph INNER["Inner Loop: Single-Variable Kernel Funnel"]
    S1["1. Select & Deduplicate<br/>closed-index + byte floor + ablation bound"]
    S2["2. Single-Variable Edit + Static Preflight<br/>explicit --control + AST policy + native identity"]
    S2B["2b. Optional Pre-GPU UQ Gate<br/>EliteArchive + CRC + ShapeEarlyStopper + ShapeRouter"]
    S3["3. Isolated Paired Benchmark<br/>1 process x 1 source x 1 case · ABBA/BAAB · cold flush · GPU load guard"]
    S4["4. Hardened Correctness Oracle<br/>multi-scale probes · NaN poison · same-address rewrite · algebraic linearity"]
    S5["5. Combine, Log & Freeze<br/>single writer per GPU · EXPERIMENTS.tsv + NOTES (<=40 lines) + SHA256SUMS"]
    S1 --> S2 --> S2B --> S3 --> S4 --> S5
  end

  subgraph OUTER["Outer Loop: Monotonic Evaluator Hardening"]
    INC["Real incident / false positive / noise misread"]
    MUT["Mutant audit of the oracle itself"]
    UP["Lift rule to highest executable tier:<br/>guard -> lint/script -> regression test -> prose"]
    INC --> MUT --> UP
  end

  S3 -.->|"7-state verdict"| OUTER
  S4 -.->|"oracle gap or byte-floor violation"| OUTER
  OUTER -.->|"tighter checks only"| INNER
```

## Quickstart

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi
pip install -e .

# Zero-GPU walkthrough: scale-0.125 trap, mutant audit, isolated paired run, ledger lint
python3 examples/sparse_attention_demo/run_demo.py

# Built-in oracle selftest & full test suite
kernel-agent-rsi oracle-selftest
python3 -m unittest discover -s tests -v
```

## Why This Exists (Sanitized Empirical Grounding)

This harness abstracts an iterative sparse-attention kernel optimization campaign (14 causal shapes, pure-DSL constraints, independent online evaluation):

| Metric | Value |
|---|---|
| Total mechanism experiments logged | 2,314 |
| Experiments with measured gain | 295 (12.7%) |
| Evaluator-hardening commits (7 scripts) | 23 |
| Workflow rule revisions | 42 |
| Full qualification checks per candidate | 342 |
| Total latency across 14 shapes (baseline -> frozen) | 643 us -> 231 us (2.8x) |
| Mutant max abs error at `scale=0.125` vs `scale=1.0` | ~0.0027 (bypasses `atol=1e-2`) vs ~2.39 (caught) |

The key finding: tightening the evaluator mattered as much as editing kernels. Every loophole left open (wrong route hit, external GPU load, uniform low-scale inputs, pooled variance) turns agent search into false-positive optimization.

See [docs/evaluator-hardening.md](docs/evaluator-hardening.md) for the 7 real tightening incidents and 15 workflow write-back lessons.

## Modules

| Module | Role |
|---|---|
| `kernel_agent_rsi/gpu_monitor.py` | Pluggable external GPU utilization monitors (`nvidia-smi`, `rocm-smi`, `mx-smi`, `noop`, `mock`) + strict `kernel-agent-rsi-env/v1` validator |
| `kernel_agent_rsi/verdict.py` | 7-state paired-difference verdict engine + compact `VERDICT.md` renderer |
| `kernel_agent_rsi/paired.py` | Process-isolated ABBA/BAAB paired benchmark runner (one source, one case per subprocess) |
| `kernel_agent_rsi/oracle.py` | Source-bound holdout reservation, `NaN`-poisoned same-address checker, mutant audit, physical byte-floor gate |
| `kernel_agent_rsi/preflight.py` | AST-only static compliance checker (never imports candidate code) |
| `kernel_agent_rsi/pruning.py` | Optional stdlib UQ primitives: `EliteArchiveContext`, `ConformalRiskCalibrator`, `BettingEProcessMonitor`, `ShapeEarlyStopper` |
| `kernel_agent_rsi/routing.py` | Optional stdlib budgeted shape dispatch router (`ShapeRouter`, `fit_router`) |
| `kernel_agent_rsi/ledger.py` | 11-column `EXPERIMENTS.tsv` linter, `closed-index` search & `family x case` matrix, `FREEZE.json` / `SHA256SUMS` writer |
| `kernel_agent_rsi/runner.py` | Resumable local/SSH job controller (`prepare`, `start`, `status`, `follow`, `collect`) with exit 75 timeout semantics |
| `kernel_agent_rsi/cli.py` | Unified `kernel-agent-rsi` CLI |

## 7-State Verdict Engine

Per-pair reduction is `100 * (1 - candidate / control)`. Empirical noise margin is `max(floor_pct, 3 * stdev / sqrt(n_pairs))`.

| Verdict | Meaning | Exit Code |
|---|---|---:|
| `GAIN` | Mean reduction exceeds empirical margin; identity, cold flush, GPU load, and correctness all pass | 0 |
| `REGRESSION` | Mean slowdown exceeds empirical margin | 0 |
| `INCONCLUSIVE` | Too few pairs (`< min_pairs`) or effect sits inside noise margin | 0 |
| `NOISY` | Balanced schedule halves or repeated valid runs show opposing significant signs | 0 |
| `CONTROL_ONLY` | Same-source A/A within margin or explicitly unchanged control path | 0 |
| `INCORRECT` | Correctness check failed or missing | 2 |
| `CHECK_MEASUREMENT` | Missing/invalid cold flush, non-zero external GPU load, cache collision, native `.text` drift, or A/A drift | 2 |

## CLI Commands

```bash
kernel-agent-rsi preflight candidate.py --policy templates/policy.json
kernel-agent-rsi oracle-selftest
kernel-agent-rsi byte-floor --measured-us 1.8 --bytes 4194304 --bandwidth-gbps 1000 --launch-us 2.0
kernel-agent-rsi paired --adapter adapter.py --control base.py --candidate cand.py --cases 6 --output-dir out/
kernel-agent-rsi verdict out/paired.json --markdown
kernel-agent-rsi closed-index templates/EXPERIMENTS.tsv --families
kernel-agent-rsi ledger-lint templates/EXPERIMENTS.tsv
kernel-agent-rsi calibrate-crc losses.json --alpha 0.10
kernel-agent-rsi monitor-loss scalar_losses.json --alpha 0.10 --delta 0.05
kernel-agent-rsi freeze --candidate cand.py --artifact out/VERDICT.md --output-dir freeze/
kernel-agent-rsi run prepare attempt/ --job-id exp1 --command-json '["python3","job.py"]' --file job.py=job.py
```

## Agent Skill & Templates

Drop [skills/kernel-agent-rsi/SKILL.md](skills/kernel-agent-rsi/SKILL.md) into Claude Code (`~/.claude/skills/`), Codex, or Antigravity (`~/.agents/skills/`). Starter project files live in [templates/](templates/): `AGENTS.md`, `NOTES.md`, `CANDIDATES.md`, `EXPERIMENTS.tsv`, and `policy.json`.

## Docs

- [Architecture & Verdict Math](docs/architecture.md)
- [Budgeted Pruning, Early Stopping & Routing](docs/uq-pruning.md)
- [Evaluator Hardening & Incidents](docs/evaluator-hardening.md)
- [Agent Protocol](docs/agent-protocol.md)
- [Key Design Decisions](docs/decisions.md)

## License

[MIT](LICENSE)
