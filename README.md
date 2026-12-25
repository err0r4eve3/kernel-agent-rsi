# kernel-agent-rsi

**English** | [简体中文](README.zh-CN.md)

An evaluator-first **Go + Rust (`CGO_ENABLED=0`, zero-Python control plane)** framework for GPU kernel optimization with **sealed campaign ledgers**, **three-layer provenance memory**, and a **mechanical RSI-Lint loop**.

Codex, Claude Code, Antigravity, Gemini CLI, or your own coding agent writes the kernels. `kernel-agent-rsi` selects parents and directions, evaluates every candidate in process-isolated background workers, re-tests the champion on fresh seeds, and records an immutable ledger:

```bash
kernel-agent-rsi campaign start --baseline kernel.cu --adapter-spec adapter-spec.json --cases 1,2,3 --max-submissions 40
kernel-agent-rsi campaign run --agent codex --workspace ./work   # or: --agent claude, --agent custom -- <command>
```

The same five campaign operations (`start`, `next`, `submit`, `result`, `finish`) work over stdio MCP and CLI. See [Agent Protocol](docs/agent-protocol.md).

```mermaid
flowchart TB
  A["External coding agent: Codex, Claude Code, Antigravity, Gemini CLI, custom"]
  subgraph GO["Go Control Plane (CGO_ENABLED=0: kernel-agent-rsi, karsi-ctl, karsi-relay, karsi-rsi)"]
    MCP["stdio MCP Server and CLI (internal/mcp, internal/tools)"]
    C["Campaign and Search Engine (internal/search, internal/campaign, internal/evo)"]
    F["Tiered Funnel (internal/funnel): T0 Lint + ISA Gate -> T1 Cached + EarlyStop -> T2 Isolated ABBA/BAAB"]
    Q["GPU Queue, PGID Isolation and Probes (internal/queue, internal/scheduler, internal/proc, internal/probe)"]
    AD["Process-Isolated Adapters and Profilers (internal/adapter, internal/profiler)"]
    M["3-Layer Provenance Memory, Hardware KB and SQLite Store (internal/memory, hardware/profiles, internal/store)"]
    GW["LLM Gateway, Advisor Relay and RSI Dual-Loop (internal/gateway, internal/relay, internal/rsi, internal/datarsi)"]
  end

  subgraph RS["Rust Deterministic Core (karsi-verify, karsi-ipc/v1 JSON-lines)"]
    V["7-State Verdict Engine, Bonferroni FWER, regrade_diff"]
    O["Two-Sided Variant Zoo, Signed and Radial ULP Bias, Attention Roofline"]
    U["UQ Math: CRC, Betting E-Process, ShapeEarlyStopper, ShapeRouter"]
    L["Lexer Linter (KP01-KP28, ML01-ML10, LL01-LL05), Diagnostics, leak-check"]
  end

  A <-->|"start, next, submit, result, finish"| MCP
  MCP --> C --> F --> Q --> AD
  MCP --> M
  C --> GW --> M
  GO <-->|"karsi-ipc/v1 (JSON-lines, zero CGO, -pgid timeout)"| RS
  M -->|"mandatory memlint write gate"| L
```

## Quickstart

### Build and Install from Source

Requires Go (per `go.mod`) and a Rust stable toolchain:

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi

# Build Rust verifier (target/release/karsi-verify) and all 4 zero-CGO Go CLIs (bin/*)
make build

# Run Rust + Go unit, golden-vector, IPC fault-injection, and PGID cleanup tests
make test

# Run Go race detector across internal packages
make test-race

# Run architecture lint, real-boundary audit, selftest, leak-check, and zero-GPU demo
make check

# Install binaries, kb/, hardware/, skill, and MCP config into ~/.local (optional ADAPTER_SPEC=...)
make install ADAPTER_SPEC=examples/c_cpu_adapter/adapter-spec.json
```

### Install from an Offline Release Bundle

Prebuilt release tarballs (`linux-amd64` and `linux-arm64` static musl, `darwin-arm64`) package all 5 binaries alongside `kb/`, `hardware/`, `docs/`, `templates/`, `skills/kernel-agent-rsi/`, `examples/`, `install.sh`, `CODEX-START.md`, `MANIFEST.json`, and `SHA256SUMS`:

```bash
tar -xzf kernel-agent-rsi-<version>-linux-amd64.tar.gz
cd kernel-agent-rsi-<version>-linux-amd64
./install.sh --adapter-spec /path/to/adapter-spec.json
```

Pass `--adapter-later` if you want to register the MCP server first and supply `--adapter-spec` when starting each campaign. Ensure `~/.local/bin` is on `PATH`.

---

## Integration Guide

Pick the integration path that matches your environment:

| Scenario | Recommended Path | Entry Point |
|---|---|---|
| Interactive or unattended optimization with Codex, Claude Code, Antigravity, or Gemini CLI | Path 1: External Coding Agent (MCP + Skill) | `install.sh` / `make install`, `campaign start`, `campaign run` |
| Plugging in your own CUDA, ROCm/HIP, MetaX MACA, Triton, or C kernel benchmark | Path 2: Custom Evaluation Adapter | `--adapter-spec adapter-spec.json` |
| Intranet OpenAI-compatible model loop, or air-gapped human bridge to an external frontier model | Path 3: Standalone Search & Advisor Relay | `kernel-agent-rsi optimize`, `karsi-relay` |
| Live campaign monitoring, 4D causal attribution, or offline dataset/harness evolution | Path 4: Operations & Offline RSI Flywheel | `karsi-ctl`, `karsi-rsi` |

### Path 1: Connect an External Coding Agent (MCP + Skill / CLI)

#### 1. Register MCP and Install the Agent Skill

`./scripts/install_codex_bundle.sh` (in a built source checkout) and `./install.sh` (in an unpacked release bundle) accept identical flags. Existing config files are backed up as `*.bak.karsi`, and dotfile symlinks are preserved:

```bash
# Auto-detect installed clients (Codex, plus Claude Code and Antigravity when present)
./scripts/install_codex_bundle.sh --adapter-spec examples/cuda_adapter/adapter-spec.json

# Target specific clients and also install the skill into a project workspace
./scripts/install_codex_bundle.sh \
  --client codex --client claude --client antigravity \
  --project-dir /path/to/kernel-repo \
  --adapter-spec /path/to/adapter-spec.json

# Upsert directly into any mcpServers JSON file without running the full installer
./bin/kernel-agent-rsi mcp \
  --adapter-spec /path/to/adapter-spec.json \
  --write-config ~/.gemini/config/mcp_config.json
```

| Client Flag | MCP Configuration Written | Skill Directory |
|---|---|---|
| `--client codex` | `~/.codex/config.toml` (`[mcp_servers.kernel-agent-rsi]` + GPU/toolchain `env_vars`) | `~/.agents/skills/kernel-agent-rsi` |
| `--client claude` | `claude mcp add --scope user kernel-agent-rsi` | `~/.claude/skills/kernel-agent-rsi` |
| `--client antigravity` | `~/.gemini/config/mcp_config.json` (`mcpServers.kernel-agent-rsi`) | `~/.agents/skills/kernel-agent-rsi` |
| `--client gemini` | `~/.gemini/settings.json` (`mcpServers.kernel-agent-rsi`) | `~/.agents/skills/kernel-agent-rsi` |
| `--client other` / `--mcp-config <file>` | `~/.local/share/kernel-agent-rsi/mcp.json` (and `<file>` when `--mcp-config` is set) | `~/.agents/skills/kernel-agent-rsi` |

#### 2. Run a Campaign (Interactive, Unattended, or Pure CLI)

- **Interactive agent session**: Lock the baseline, adapter, cases, and budget first (sealed files cannot be altered once started), then prompt your coding agent in the same workspace:
  ```bash
  kernel-agent-rsi campaign start \
    --baseline kernel.cu \
    --adapter-spec adapter-spec.json \
    --cases 1,2,3 \
    --max-submissions 40 \
    --max-wall-seconds 28800
  ```
  Prompt for the agent:
  ```text
  Use the kernel-agent-rsi skill to continue the active campaign until the budget is spent, then report the speedup from campaign_finish.
  ```

- **Unattended multi-session launcher**: Automatically starts fresh agent sessions across context limits or stream drops, installs a `Stop` hook for Claude Code while budget remains, and runs the fresh-seed champion re-test on completion:
  ```bash
  kernel-agent-rsi campaign run --agent codex --workspace ./work
  kernel-agent-rsi campaign run --agent claude --model claude-sonnet-4-6 --workspace ./work
  kernel-agent-rsi campaign run --agent custom --workspace ./work -- my-agent --mcp {mcp_config} {prompt}
  ```
  Session logs and token usage are recorded under `.karsi-campaigns/<campaign-id>/sessions/`.

- **Shell-only CLI fallback (no MCP required)**:
  ```bash
  kernel-agent-rsi campaign next
  kernel-agent-rsi campaign submit --path cand.cu --parent root --purpose quick --family vec-load --hypothesis "float4 loads cut global transactions" --wait
  kernel-agent-rsi campaign submit --path cand.cu --parent root --purpose score --family vec-load --hypothesis "float4 loads cut global transactions" --wait
  kernel-agent-rsi campaign finish
  ```
  Use `--purpose ablate` to time a kernel with a stage removed in alternating pairs with its parent (upper-bound check, never promoted, first 12 free), `quick` for a fast check + short timing, and `score` for a full funnel judgement eligible to win.

- **MCP tool scoping**: By default, `kernel-agent-rsi mcp` runs with `--tools campaign`, exposing only ledger-safe campaign operations plus `kb_search`, `kb_get`, `hw_get`, and `profile_analyze`. Pass `--tools all` when you want direct `screen`, `lint`, `recall`, and diagnostic tools outside a sealed campaign, and `--allow-root <dir>` (repeatable) to grant path access outside the working directory.

### Path 2: Wire Your Own Kernel & Hardware Adapter (`--adapter-spec`)

`adapter-cmd` isolates compilation, reference generation, correctness checks, sanitizers, and timed runs in separate OS process groups without requiring Python in the control plane. A minimal `adapter-spec.json` looks like:

```json
{
  "compile_cmd": ["nvcc", "-O3", "--ptxas-options=-v", "-arch=sm_89", "{spec_dir}/harness.cu", "{source}", "-o", "{artifact}"],
  "reference_cmd": ["{spec_dir}/build/reference_runner", "--case", "{case}", "--mode", "{mode}", "--seed", "{seed}", "--out", "{ref_out}"],
  "check_cmd": ["{artifact}", "--mode", "check", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}", "--oracle-out", "{oracle_out}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--seed", "{seed}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"],
  "harness_files": ["harness.cu", "reference_runner.cu"],
  "structured_errors": true,
  "timeout_sec": 120,
  "isolate_env": ["CUDA_CACHE_DISABLE=1"]
}
```

Key adapter invariants:
- **Template variables**: `{source}`, `{artifact}`, `{case}`, `{mode}`, `{seed}`, `{ref_out}`, `{oracle_out}`, `{samples}`, `{flush_bytes}`, `{cache_dir}`, `{device_index}`, and `{spec_dir}` (directory containing `adapter-spec.json`).
- **Sealed harness files**: Every file in `harness_files` (plus referenced runner scripts) is SHA-256 hashed into check cache keys and sealed during campaigns; modifying a sealed file marks the submission `void` without charging budget.
- **Cold-cache & post-bench replay proof**: In `cold` timing mode, `bench_cmd` stdout must report `{"samples_us":[...],"pre_call_flushes":N}` with `N > 0` (or configure `flush_cmd`), otherwise `karsi-verify` rejects the run as `CHECK_MEASUREMENT`. Adapters also run an untimed in-process correctness check after the last timed iteration using `seed + KARSI_REPLAY_SEED_OFFSET` (`post_bench_replay`).
- **Smoke-test your adapter** before starting a campaign:
  ```bash
  kernel-agent-rsi screen --control baseline.cu --candidate candidate.cu --cases 1,2 --adapter-spec adapter-spec.json
  ```

Shipped adapter templates, profilers, and hardware profiles:

| Directory / File | Target Stack | Highlights |
|---|---|---|
| [examples/c_cpu_adapter/](examples/c_cpu_adapter/README.md) | Host C (`cc`) | Zero-GPU native binary funnel test (`control.c`, `fast.c`, `broken.c`) |
| [examples/cuda_adapter/](examples/cuda_adapter/README.md) | NVIDIA CUDA (`nvcc`) | `ptxas` diagnostics, `compute-sanitizer`, L2 cold flush, artifact signature check |
| [examples/adapters/rocm-hip.json](examples/adapters/README.md) | AMD ROCm (`hipcc`) | Native HIP execution; pairs with [hardware/profiles/rx7900xtx-gfx1100.json](hardware/README.md) |
| [examples/maca_adapter/](examples/maca_adapter/README.md) | MetaX MACA (`mxcc`) | `mx-smi`, `mcprofiler`, `bwrap` sandbox, `remote-ssh-worker.sh`, Day-0 probes, Wave64 `KP11–KP14`/`KP22–KP25` |
| [examples/flashinfer_trace_adapter/](examples/flashinfer_trace_adapter/) | PyTorch / Triton / FlashInfer | `lint-policy.triton.json` (`KP18–KP21`, `KP27`), strided/logit/determinism runtime gates |
| [examples/adapters/](examples/adapters/README.md) | Triton, KernelBench, FlashInfer | Declarative bridge templates (`triton-bridge.json`, `kernelbench-bridge.json`, `flashinfer-bridge.json`) |
| [examples/flash_mla_playbook/](examples/flash_mla_playbook/README.md) | FlashMLA / DSA Attention | Slow-LLM config, attention roofline workloads, parameter sweep, `dispatch_router.h` |
| [examples/profilers/](examples/profilers/README.md) | `ncu`, `nsys`, `mcprofiler`, `rocprofv3`, `custom` | External `--arch-spec`, 3-limit occupancy, stall-to-action routing, offline `--parse-file` |
| [hardware/](hardware/README.md) | Dual-fingerprint Hardware KB | `hw probe\|import\|record\|show\|export` separating `hardware` vs `toolchain` staleness |

### Path 3: Standalone Autonomous Search & Air-Gapped Advisor Relay

When you do not have an external coding agent in the environment, run the built-in search engine against any OpenAI-compatible endpoint (vLLM, SGLang, LiteLLM) or custom command proposer:

```bash
# Built-in search loop with interactive GPU micro-loop (quick_eval / profile_kernel / submit_candidate)
./bin/kernel-agent-rsi optimize \
  --config examples/flash_mla_playbook/optimize-config.slow-llm.json \
  --proposer openai \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model glm-5.3 \
  --allow-no-api-key \
  --use-tool-loop \
  --stream --disable-thinking-on-repair --enable-crossover --devices 0

# Hardware-pruned zero-LLM multi-fidelity parameter autotune
./bin/kernel-agent-rsi autotune --template kernel.cu.tmpl --tune-space space.json --control parent.cu --cases 1,2 --adapter-spec adapter-spec.json
```

For **air-gapped intranet containers** where only a smaller self-hosted model is reachable, `karsi-relay` lets a human carry a redacted `<= 6 KB` digest to an external frontier model and feed its reply back as guarded hypothesis cards (see [docs/relay.md](docs/relay.md)):

```bash
# 1. Start local relay web console (http://127.0.0.1:8765) to copy a redacted digest & ingest advisor cards
./bin/karsi-relay serve --queue relay/queue.json --config optimize-config.json --summary out/optimize-summary.json

# 2. Drive optimize with karsi-relay enforcing per-card scope and edit guardrails around the intranet model
KARSI_PROPOSER_TIMEOUT=35m ./bin/kernel-agent-rsi optimize --config optimize-config.json \
  --proposer cmd --proposer-cmd '["./bin/karsi-relay","propose","--queue","relay/queue.json",
    "--inner","openai","--base-url","http://127.0.0.1:8000/v1","--model","glm-5.3","--allow-no-api-key",
    "--log","relay/guard.jsonl"]'
```

### Path 4: Live Monitoring, Causal Attribution & Offline RSI Flywheel

```bash
# Live terminal dashboard over campaign SQLite ledgers (animated while a submission runs; --no-motion repaints only on refresh)
./bin/kernel-agent-rsi top --db .karsi

# Iterations and convergence of the five RSI layers (candidates, playbook, failure rules, harness, memory gate); --replay plays the recorded history
./bin/kernel-agent-rsi top --rsi --db .karsi
./bin/kernel-agent-rsi top --replay --db .karsi

# Render 4D causal attribution waterfall (intent, static ISA/resource diff, SOL buckets, hunk dropout)
./bin/karsi-ctl explain --run-dir out/

# Local credential-injecting LLM egress gateway for sandboxed workers (workers see only a placeholder token)
./bin/karsi-ctl gateway serve --rules gateway-rules.json --default-upstream https://api.openai.com

# Audit campaign trajectories read-only, ingest into SQLite Data RSI, curate ACE bullets, and run the 4-stage flywheel
./bin/karsi-rsi audit-trajectory --db .karsi-campaigns --format md
./bin/karsi-rsi ingest --db karsi.db --campaign mla-r1 --arch sm_89 --memory-root .karsi-memory --summaries out/optimize-summary.json
./bin/karsi-rsi curate --db karsi.db --campaign mla-r1
./bin/karsi-rsi transfer --db karsi.db --from mla-r1 --to mla-r2 --arch sm_89 --bottleneck memory
./bin/karsi-rsi flywheel --db karsi.db --campaign mla-r1 --arch sm_89 --state-dir .karsi-rsi-state --out-dir out/rsi-flywheel
```

---

## Binaries, Scripts & Reference

### The 5 Binaries

| Binary | Language | Responsibility |
|---|---|---|
| `bin/kernel-agent-rsi` | Go (`CGO_ENABLED=0`) | Primary control plane: `campaign`, `screen`, `replay`, `optimize`, `autotune`, `profile`, `diag`, `hw`, `kb`, `memory`, `brief`, `patch`, `probe`, `bench`, `queue`, `rsi`, `mcp`, and built-in adapters |
| `target/release/karsi-verify` (`bin/karsi-verify` in bundles) | Rust | Single-source-of-truth verifier (`karsi-ipc/v1`): 7-state verdicts, FWER, Variant Zoo, signed/radial ULP bias, roofline, UQ primitives, lexer linter (`KP01–KP28`, `ML01–ML10`, `LL01–LL05`), secret redaction, `leak-check` |
| `bin/karsi-ctl` | Go (`CGO_ENABLED=0`) | SQLite campaign governance (`init`, `seal`, `verify`, `headroom`), critical `review`, `watch` TUI monitor, `explain` causal waterfall, `harness` surface validator, `task` lifecycle, and `gateway serve` |
| `bin/karsi-relay` | Go (`CGO_ENABLED=0`) | Air-gapped human advisor bridge (`serve`, `digest`, `ingest`, `queue`, `skip`, `sync`, `export --format aka`) and edit-guarded `propose` wrapper |
| `bin/karsi-rsi` | Go (`CGO_ENABLED=0`) | SQLite Data & Harness RSI dual-loop (`ingest`, `curate`, `active-context`, `transfer`, `rubrics`, `audit-trajectory`, `distill`, `audit`, `export`, `regrade-rebuild`, `evolve-rules`, `evolve-harness`, `flywheel`, `rollback`) |

### Repository Scripts & Makefile Targets

All repository scripts in `scripts/` are pure POSIX `sh` (zero Python) and safe for air-gapped containers:

| Script / Target | Purpose |
|---|---|
| `scripts/install_codex_bundle.sh` (`make install`, `./install.sh` in bundles) | Installs all 5 binaries, `kb/`, `hardware/`, `docs/`, `templates/`, `examples/`, `skills/kernel-agent-rsi/`, and MCP server configs (`codex`, `claude`, `antigravity`, `gemini`, `other`, `--mcp-config`), then runs offline `selftest` + `kb`/`hw` discovery checks |
| `scripts/package_release.sh` (`make release-bundle`) | Stages and packs `dist/kernel-agent-rsi-<ver>-<target>.tar.gz` + `.sha256` with `MANIFEST.json` and `SHA256SUMS`. `--verify` executes an isolated end-to-end unpack, symlink-safe install, `selftest`, `kb`/`hw` discovery, and stdio MCP smoke test |
| `scripts/arch_lint.sh` (run by `make check`) | Enforces [docs/arch-contract.json](docs/arch-contract.json) rules `A1–A7`: L0→L4 lower-triangular package imports, single `internal/gateway` HTTP gate, single `internal/probe` SMI/proc boundary, single `internal/proc` PGID/exec boundary, zero orphan packages, and `Makefile` CLI build coverage (`--selftest` validates negative + positive fixtures) |
| `scripts/real_boundary_audit.sh` (run by `make check`) | Enforces wiring checks `C1–C6`: existence of relative paths in `examples/*/*.json`, T0 `karsi-verify lint kernel` on shipped `.cu/.c/.py` kernels, production callers for core verification/search APIs, active `specs/` vs `go.mod` consistency, `arch_lint.sh`, and `OptimizeConfig` consumption (`--selftest` included) |

### Environment Variables

| Variable | Default / Discovery | Effect |
|---|---|---|
| `KARSI_CAMPAIGN_ROOT` | `.karsi-campaigns` | Root directory storing campaign ledgers, copied sources, and `sessions/` logs |
| `KARSI_VERIFY_BIN` | Auto-discovered (`target/release/`, `bin/`, `PATH`) | Explicit path to the `karsi-verify` Rust binary |
| `KARSI_KB_DIR` | Auto-discovered (`./kb`, `<prefix>/kb`) | Read-only hardware & Kernel Zoo reference cards directory |
| `KARSI_HARDWARE_DIR` | Auto-discovered (`./hardware/profiles`, `<prefix>/hardware/profiles`) | Public dual-fingerprint hardware profile directory (`karsi-hardware-profile/v1`) |
| `KARSI_MEMORY_ROOT` | `.karsi-memory` | Default 3-layer provenance memory root for `optimize` |
| `KARSI_DB_PATH` | (optional) | Default SQLite store path for `optimize` long-horizon playbook & telemetry |
| `KARSI_RSI_STATE_DIR` | `.karsi-rsi-state` | State and backup directory for promoted `verifier_rules.json` and Harness RSI |
| `KARSI_GPU_LOCK_DIR` | Per-user OS temp/runtime lock dir | Directory holding cross-process per-GPU `flock` lock files |
| `KARSI_ADAPTER_TIMEOUT_SEC` | Adapter `timeout_sec` | Override subprocess timeout (seconds) for adapter commands |
| `KARSI_PROPOSER_TIMEOUT` | `30m` | Subprocess timeout (Go duration, e.g. `35m`) for `--proposer cmd` |
| `KARSI_ENV_PASSTHROUGH` | Non-secret env vars | Comma-separated extra environment variable names allowed into isolated child processes |

### Core CLI Quick Reference

```bash
# Rust deterministic verifier (karsi-verify)
./target/release/karsi-verify selftest
./target/release/karsi-verify leak-check .
./target/release/karsi-verify lint kernel examples/sparse_attention_demo/bad_kernel.txt
./target/release/karsi-verify lint memory note.md
./target/release/karsi-verify roofline --measured-us 1200 --flops 1e9 --bytes 4e6 --peak-gflops 1000 --bandwidth-gbps 1000

# Funnel screening, promotion-policy replay & profiling (kernel-agent-rsi)
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --record-file recording.jsonl
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --promotion-rule guardrail --guardrail-pct 3
./bin/kernel-agent-rsi replay --recording recording.jsonl
./bin/kernel-agent-rsi profile --backend ncu --parse-file testdata/profilers/ncu_raw.csv --arch-spec examples/profilers/arch_generic_gpu.json --memory-root .karsi-memory
./bin/kernel-agent-rsi probe --host --env --gpu nvidia-smi --device 0

# Diagnostics, patching, roofline & dispatch router codegen
./bin/kernel-agent-rsi diag compiler --file build.err
./bin/kernel-agent-rsi diag ptxas --file ptxas.log
./bin/kernel-agent-rsi diag resource-diff --control-log ctrl.log --candidate-log cand.log --arch-spec my-arch.json --threads 256
./bin/kernel-agent-rsi diag numerical --file check.err --warp-size 64
./bin/kernel-agent-rsi diag ir --file kernel.ptx --arch-spec my-arch.json
./bin/kernel-agent-rsi patch --control parent.cu --out cand.cu --param BLOCK_M=128 --param NUM_WARPS=8
./bin/kernel-agent-rsi bench attention-roofline --file examples/flash_mla_playbook/workloads_public.json --arch-spec my-arch.json
./bin/kernel-agent-rsi bench router-fit --file matrix.json --emit-header dispatch_router.h

# Hardware KB, 3-layer provenance memory & `$HOME`-isolated RSI gate
./bin/kernel-agent-rsi hw probe --gpu auto --memory-root .karsi-memory
./bin/kernel-agent-rsi hw show --format summary
./bin/kernel-agent-rsi kb search --query "register spill occupancy"
./bin/kernel-agent-rsi memory closed-index --root .karsi-memory --closed-only
./bin/kernel-agent-rsi memory recall --root .karsi-memory --query "vec4"
./bin/kernel-agent-rsi memory regrade --root .karsi-memory --oracle-version oracle-v2 --floor-pct 1.0
./bin/kernel-agent-rsi memory export-rlvr --root .karsi-memory --file rlvr.jsonl --closed-only
./bin/kernel-agent-rsi rsi enforcers --root .karsi-memory
```

---

## Why Go + Rust + Sealed Ledger + 3-Layer Memory?

When fast or cost-effective models run long kernel optimization campaigns, prompt-only rules get skipped and split Python/Rust evaluators drift apart:

- **Single-Source-of-Truth Verifier (`karsi-verify`)**: Rust owns 7-state verdicts, Bonferroni FWER scaling, two-sided Variant Zoo + signed/radial ULP bias checks, UQ math, secret redaction, `leak-check`, and lexer-based linting (`KP01–KP28`, `ML01–ML10`, `LL01–LL05`). Both Rust and Go test against `testdata/golden_vectors.json`.
- **Hardened Process & GPU Boundaries (`internal/proc`, `internal/verify`, `internal/adapter`, `internal/queue`)**: Every subprocess runs in its own POSIX process group (`Setpgid`) with `-pgid` `SIGKILL` timeout cleanup and secret-variable scrubbing. Cross-process `flock` serializes per-GPU access, L2 episode appends, L1 note writes, and queue transitions.
- **Sealed Campaign Ledger (`internal/search`, `internal/campaign`)**: Starting a campaign locks the baseline, adapter spec, harness files, cases, and budget. Evaluations run outside the agent session; file hash mismatches void the run without deducting budget, and reported wins come exclusively from fresh-seed champion re-testing.
- **Tiered Feedback Funnel (`internal/funnel`)**: `T0` lexer preflight (`KP01–KP28`) and static ISA/resource gates block reward-hacking patterns (comment-in-string tricks, reflection, library delegation `KP21`, Wave64 mask hazards `KP11–KP14`, unpromoted 32-bit stride offsets `KP27`, unpaired bulk async barriers `KP28`) before touching a GPU; `T1` uses baseline caches and `ShapeEarlyStopper` to drop slow candidates early; `T2` runs fresh process-isolated ABBA/BAAB paired benchmarks with in-process untimed `post_bench_replay`.
- **3-Layer Provenance Memory & Dual-Fingerprint Hardware KB (`internal/memory`, `hardware/profiles/`)**: Append-only L2 `episodes/` (JSONL + snapshots + SHA-256 + `supersedes` re-test corrections) back `memlint`-gated L1 `notes/` and byte-bounded L0 `index.md`. Hardware profiles separate `hardware` topology facts from `toolchain` facts so driver or compiler upgrades mark only toolchain ceilings `stale`.
- **RSI Enforcement Ladder & Shadow Gate (`internal/rsi`, `internal/harness`)**: Rules live at the strongest tier (`guard > lint > gate > prose`). Offline `dream` and `karsi-rsi` stage updates and validate them in a 3-arm sandbox **outside `$HOME`** with a mandatory `no_memory` control arm before promotion (with one-command `rollback`).

## Sanitized Empirical Grounding

This framework distills an iterative sparse-attention kernel optimization campaign (14 causal shapes, pure-DSL constraints, independent online evaluation):

| Metric | Value |
|---|---|
| Total mechanism experiments logged | 2,314 |
| Experiments with measured gain | 295 (12.7%) |
| Evaluator-hardening commits (7 scripts) | 23 |
| Workflow rule revisions | 42 |
| Full qualification checks per candidate | 342 |
| Total latency across 14 shapes (baseline -> frozen) | 643 us -> 231 us (2.8x) |
| Mutant max abs error at `scale=0.125` vs `scale=1.0` | ~0.0027 (bypasses `atol=1e-2`) vs ~2.39 (caught) |

See [docs/evaluator-hardening.md](docs/evaluator-hardening.md) for the 7 real tightening incidents and 15 workflow write-back lessons.

## Documentation Index

- [Agent Protocol (`start` / `next` / `submit` / `result` / `finish`)](docs/agent-protocol.md)
- [Offline Bundle & Coding Agent Setup (中文)](docs/codex-bundle.md)
- [Air-Gapped Advisor Relay & Weak-Model Guardrails (`karsi-relay`, 中文)](docs/relay.md)
- [Architecture & Verdict Math](docs/architecture.md)
- [Machine-Readable Layer Contract (`L0`–`L4`)](docs/arch-contract.json)
- [Budgeted Pruning, Early Stopping & Routing](docs/uq-pruning.md)
- [Evaluator Hardening & Incidents](docs/evaluator-hardening.md)
- [Field Lessons from Flash / C600 Campaigns](docs/campaign-lessons-flash-c600.md)
- [Key Design Decisions](docs/decisions.md)

## License

[MIT](LICENSE)
