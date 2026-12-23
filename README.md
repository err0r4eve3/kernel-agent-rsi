# kernel-agent-rsi

**English** | [简体中文](README.zh-CN.md)

An evaluator-first, **Go + Rust (zero-CGO, zero-Python)** framework for agentic GPU kernel optimization with **three-layer provenance memory** and a **mechanical RSI-Lint loop** — designed so weaker/fast models (e.g. Flash-tier) cannot bypass verification, repeat dead-end ideas, or corrupt project memory.

**It is not a coding agent.** Codex, Claude Code, Antigravity or any other agent writes the kernels. This project picks the direction, judges every kernel in the background, re-tests the winner and keeps the ledger:

```bash
kernel-agent-rsi campaign start --baseline kernel.cu --adapter-spec adapter-spec.json --cases 1,2,3 --max-submissions 40
kernel-agent-rsi campaign run --agent codex --workspace ./work   # or: --agent claude, --agent custom -- <command>
```

The same five operations (`start`, `next`, `submit`, `result`, `finish`) are MCP tools and CLI commands. See [Agent Protocol](docs/agent-protocol.md).

```mermaid
flowchart TB
  A["External coding agent<br/>Codex · Claude Code · Antigravity · ..."]
  subgraph GO["Go Control Plane (kernel-agent-rsi, CGO_ENABLED=0)"]
    F["Tiered Funnel (internal/funnel)<br/>T0 Lint -> T1 Cached + EarlyStop -> T2 Fresh ABBA/BAAB"]
    Q["Single-GPU FIFO Queue (internal/queue)<br/>POSIX flock · max 1 RUNNING"]
    M["3-Layer Provenance Memory (internal/memory)<br/>L2 episodes/ (append-only) -> L1 notes/ -> L0 index.md · BM25"]
    R["RSI Loop (internal/rsi)<br/>enforcers ladder · dream staging · Gate outside $HOME · rollback"]
    AD["Pure-Go Adapters (internal/adapter)<br/>adapter-synthetic · adapter-cmd · GPU monitor"]
    MCP["stdio MCP Server (internal/mcp)"]
    C["Campaign Service (internal/search)<br/>next · submit · result · finish · sealed ledger"]
  end

  subgraph RS["Rust Deterministic Core (karsi-verify, JSON-lines IPC)"]
    V["7-State Verdict Engine · FWER · regrade_diff"]
    O["Two-Sided Variant Zoo · Cosine+Scale · KL · Roofline"]
    U["UQ Math: CRC · Betting E-Process · ShapeEarlyStopper · Router"]
    L["Lexer Linter KP01-KP08 · ML01-ML10 · LL01-LL05 · leak-check"]
  end

  F --> Q --> AD
  GO <-->|"karsi-ipc/v1 (JSON-lines, zero CGO, pgid timeout)"| RS
  M -->|"mandatory write gate"| L
  R -->|"3-arm replay outside $HOME"| M
  A <-->|"five campaign operations"| MCP
  MCP --> C --> F
  MCP --> M
  MCP --> Q
```

## Quickstart

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi

# Build both Rust deterministic core (karsi-verify) and zero-CGO Go control plane
make build

# Run full Rust + Go unit, golden-vector, IPC fault-injection, and pgid tests
make test

# Run Go race detector on internal packages
make test-race

# Run selftest, native leak-check, and end-to-end demo (including funnel)
make check
```

### Offline Release Bundle for Coding Agents

Prebuilt release tarballs (`linux-amd64`, `linux-arm64` static musl, `darwin-arm64`) bundle all 5 binaries plus `kb/`, `docs/`, `templates/`, `skills/kernel-agent-rsi/`, `examples/`, `install.sh`, and `CODEX-START.md`. After unpacking on an offline/intranet container:

```bash
tar -xzf kernel-agent-rsi-<version>-linux-amd64.tar.gz
cd kernel-agent-rsi-<version>-linux-amd64
./install.sh --adapter-spec /path/to/adapter-spec.json
```

See [docs/codex-bundle.md](docs/codex-bundle.md) for the clients, the install flags, the first prompt and the settings for slow self-hosted models.

## Why Go + Rust (Zero Python) + 3-Layer Memory + RSI-Lint?

When cost-effective / smaller models drive iterative kernel search, prose rules are routinely skipped and dual-language Python/Rust implementations drift:
- **Single-Source-of-Truth Core (`karsi-verify`)**: Rust owns all verdicts, FWER Bonferroni scaling, Variant Zoo oracle checks, UQ math, secret redaction, repository leak scanning (`leak-check`), and lexer-based linting (`KP01–KP14`, `ML01–ML10`, `LL01–LL05`). Both Rust and Go verify against `testdata/golden_vectors.json`.
- **Hardened IPC & Subprocess Boundaries (`internal/verify`, `internal/adapter`, `internal/runner`)**: Every worker runs in its own POSIX process group (`Setpgid`), enforces timeouts with `-pgid` `SIGKILL` cleanup, and restarts cleanly on crash. Cross-process `flock` protects L2 episodes, L1 note writes, queue state, and the BM25 search index.
- **3-Layer Provenance Memory (`internal/memory`)**: File-truth `episodes/` (L2 immutable JSONL + snapshots + SHA-256) back derived `notes/` (L1 Markdown with `sources:` validated by `memlint`) and a tight `index.md` (L0 injection budget). `recall` attaches verbatim L2 excerpts to L1 hits, and `regrade` re-evaluates historical `paired.json` artifacts non-destructively when oracle thresholds tighten.
- **Tiered Feedback Funnel (`internal/funnel`)**: `T0` lexer preflight rejects cheat patterns (comment-in-string truncation, reflection, `gc.get_objects`, inline C++ hijacks, tolerance relaxations) before touching a GPU; `T1` reuses a baseline cache and `ShapeEarlyStopper` to drop slow candidates quickly; `T2` always runs a **fresh** process-isolated ABBA/BAAB paired benchmark.
- **RSI Enforcement Ladder & Shadow Gate (`internal/rsi`)**: Rules live at the strongest tier (`guard > lint > gate > prose`). Offline `dream` writes candidates to `staging/`, and `rsi gate` validates them inside an isolated sandbox **outside `$HOME`** with a mandatory `no_memory` control arm before `apply` (with `rollback` backup).

## Core Commands

```bash
# Rust deterministic verifier
./target/release/karsi-verify selftest
./target/release/karsi-verify leak-check --selftest
./target/release/karsi-verify leak-check .
./target/release/karsi-verify lint kernel examples/sparse_attention_demo/bad_kernel.txt
./target/release/karsi-verify lint memory note.md
./target/release/karsi-verify roofline --measured-us 1200 --flops 1e9 --bytes 4e6 --peak-gflops 1000 --bandwidth-gbps 1000

# Go control plane
./bin/kernel-agent-rsi selftest
./bin/kernel-agent-rsi leak-check .
./bin/kernel-agent-rsi demo
./bin/kernel-agent-rsi screen --control examples/sparse_attention_demo/control.json --candidate examples/sparse_attention_demo/fast.json --cases 1,2,3 --skip-t0 --cache-file .karsi-cache.json
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --compile-only
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --fwer-comparisons 20 --allow-identical-cases 3
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --promotion-rule guardrail --guardrail-pct 3 --record-file recording.jsonl
# Judge recorded screens again under other rules, without a GPU (optimize writes <output-dir>/recording.jsonl)
./bin/kernel-agent-rsi replay --recording recording.jsonl
./bin/kernel-agent-rsi profile --backend ncu --parse-file testdata/profilers/ncu_raw.csv --arch-spec examples/profilers/arch_generic_gpu.json --memory-root .karsi-memory
./bin/kernel-agent-rsi memory closed-index --root .karsi-memory --closed-only
./bin/kernel-agent-rsi memory mixed-effects --root .karsi-memory
./bin/kernel-agent-rsi memory append --root .karsi-memory --id exp1 --family load-width --verdict GAIN --summary "..."
./bin/kernel-agent-rsi memory verify --root .karsi-memory
./bin/kernel-agent-rsi memory note --root .karsi-memory --slug vec4 --file note.md --strict-sources
./bin/kernel-agent-rsi memory recall --root .karsi-memory --query "vec4"
./bin/kernel-agent-rsi memory regrade --root .karsi-memory --oracle-version oracle-v2 --floor-pct 1.0
./bin/kernel-agent-rsi memory export-rlvr --root .karsi-memory --file rlvr.jsonl --closed-only
./bin/kernel-agent-rsi kb search --dir kb --query "register spill occupancy"
./bin/kernel-agent-rsi diag ptxas --file ptxas.log
./bin/kernel-agent-rsi diag sanitizer --file sanitizer.log
./bin/kernel-agent-rsi optimize --control parent.cu --cases 1,2 --strategy map-elites --proposer cmd --proposer-cmd '["./my-proposer"]' --kb-dir kb --memory-root .karsi-memory
./bin/kernel-agent-rsi autotune --template kernel.cu.tmpl --tune-space space.json --control parent.cu --cases 1,2
./bin/kernel-agent-rsi bench amdahl --file ops.csv
./bin/kernel-agent-rsi bench flashinfer-import --file trace.json
./bin/kernel-agent-rsi queue status --dir .karsi-queue
./bin/kernel-agent-rsi queue pool-status --dir .karsi-pool --slots gpu0,gpu1
./bin/kernel-agent-rsi diag compiler --file build.err
./bin/kernel-agent-rsi diag resource-diff --control-log ctrl.log --candidate-log cand.log --arch-spec my-arch.json --threads 256
./bin/kernel-agent-rsi diag numerical --file check.err --warp-size 64
./bin/kernel-agent-rsi brief --memory-root .karsi-memory --kb-dir kb --family split-kv --cases 1,2 --max-bytes 3600
./bin/kernel-agent-rsi patch --control parent.cu --out cand.cu --param BLOCK_M=128 --param NUM_WARPS=8
./bin/kernel-agent-rsi bench attention-roofline --file examples/flash_mla_playbook/workloads_public.json --arch-spec my-arch.json
./bin/kernel-agent-rsi bench router-fit --file matrix.json --emit-header dispatch_router.h
./bin/kernel-agent-rsi optimize --config examples/flash_mla_playbook/optimize-config.slow-llm.json --proposer openai --llm-base-url http://127.0.0.1:8000/v1 --allow-no-api-key --stream --disable-thinking-on-repair --enable-crossover --devices 0 --prefetch 1 --batch-size 2
./bin/kernel-agent-rsi rsi enforcers --root .karsi-memory
# Tool path arguments are confined to the working directory; repeat --allow-root to add directories
./bin/kernel-agent-rsi mcp --root .karsi-memory --queue-dir .karsi-queue --allow-root /data/kernels
```

## Real GPU, MACA/FlashMLA & Official Profiler Integration (Zero Python)

- [examples/cuda_adapter/README.md](examples/cuda_adapter/README.md): wire `adapter-cmd` to `nvcc`/CUDA (or ROCm/HIP) with isolated compile, reference, check, and benchmark OS process groups, strict artifact signature checks, real cold flush proof, and optional host memory guard.
- [examples/maca_adapter/README.md](examples/maca_adapter/README.md): compliant public CLI template for `mxcc` + `mx-smi` + `mcprofiler`, `sandbox-bwrap.json`, `remote-ssh-worker.sh`, `{device_index}`, `KP11–KP14` warp64 lint, and placeholder `arch-spec.template.json` (no undisclosed hardware specs).
- [examples/flash_mla_playbook/README.md](examples/flash_mla_playbook/README.md): turnkey slow self-hosted LLM playbook for DeepSeek FlashMLA / FlashAttention / DSA sparse attention (APC prefix caching, SSE sliding keepalive, `--disable-thinking-on-repair`, non-blind error windows, IDW surrogate autotune, zero-LLM orthogonal crossover, multi-GPU `--devices`, and C11/C++17 `dispatch_router.h`).
- **v0.7–v0.9 Highlights**:
  - **C/CUDA preprocessor fix & warp64/FlashMLA lint (`KP11–KP14`)**: preserves `#include`/`#pragma` during linting and catches 32-lane masks, missing `offset=32` shuffles, divergent `__syncthreads()`, and `expf`/half-accumulator hazards.
  - **Hardware diagnostics**: NCU/mcProfiler stall-reason + L2 hit-rate lever routing, multi-compiler `diag resource-diff` (`ptxas`/VGPR/SGPR/AGPR/LDS/spill/occupancy), and `diag numerical` failure classification (`ALL_ZERO_OUTPUT`, `NAN_OR_INF`, `CONSTANT_SCALE_ERROR`, `BOUNDARY_TAIL_ERROR`, `WARP_OR_SPLIT_REDUCTION_ERROR`).
  - **High-fidelity FlashMLA/DSA Roofline**: FP8 NoPE + BF16 RoPE + FP8 scale bytes, Split-KV partial `(O, LSE)` overhead, `gather_amplification`, `wave_efficiency`, and `suggested_num_splits`.
  - **Slow-LLM & zero-LLM evolution**: APC-friendly prompt ordering + `prefix_cache_hit_pct` telemetry, adaptive thinking budget, last-to-first multi-JSON parser, non-blind repair `ErrorWindow`, Bandit mixed-effect deduplication, IDW surrogate autotune (with `regs` static pruning & no duplicate T2 re-run), orthogonal diff crossover (`A ⊕ B`), and multi-GPU `--devices` T1 sweeps.
  - **Cross-checked artifacts**: 60-point C11/C++17 `dispatch_router.h` parity test against Rust `route_select` and a real compiled C FlashMLA micro-kernel E2E test.
- [examples/profilers/README.md](examples/profilers/README.md): wire `ncu`, `nsys`, `mcprofiler`, `rocprofv3`, or `custom` profilers with external `--arch-spec`, 3-limit occupancy + single-wave diagnosis, missing-dimension upper-bound self-reporting, and `mcprofiler` fixed-window `Total Cycles` warnings.

## Sanitized Empirical Grounding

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

See [docs/evaluator-hardening.md](docs/evaluator-hardening.md) for the 7 real tightening incidents and 15 workflow write-back lessons.

## Docs

- [Architecture & Verdict Math](docs/architecture.md)
- [Budgeted Pruning, Early Stopping & Routing](docs/uq-pruning.md)
- [Evaluator Hardening & Incidents](docs/evaluator-hardening.md)
- [Agent Protocol](docs/agent-protocol.md)
- [Key Design Decisions](docs/decisions.md)

## License

[MIT](LICENSE)
