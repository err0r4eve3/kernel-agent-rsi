# kernel-agent-rsi

**English** | [简体中文](README.zh-CN.md)

An evaluator-first, **Go + Rust (zero-CGO)** framework for agentic GPU kernel optimization with **three-layer provenance memory** and a **mechanical RSI-Lint loop** — designed so weaker/fast models (e.g. Flash-tier) cannot bypass verification, repeat dead-end ideas, or corrupt project memory.

```mermaid
flowchart TB
  subgraph GO["Go Control Plane (kernel-agent-rsi, CGO_ENABLED=0)"]
    F["Tiered Funnel (internal/funnel)<br/>T0 Lint -> T1 Cached + EarlyStop -> T2 Fresh ABBA/BAAB"]
    Q["Single-GPU FIFO Queue (internal/queue)<br/>POSIX flock · max 1 RUNNING"]
    M["3-Layer Provenance Memory (internal/memory)<br/>L2 episodes/ (append-only) -> L1 notes/ -> L0 index.md · BM25"]
    R["RSI Loop (internal/rsi)<br/>enforcers ladder · dream staging · Gate outside $HOME · rollback"]
    MCP["stdio MCP Server (internal/mcp)"]
  end

  subgraph RS["Rust Deterministic Core (karsi-verify, JSON-lines IPC)"]
    V["7-State Verdict Engine & regrade_diff"]
    O["Two-Sided Variant Zoo · Cosine+Scale · KL · Roofline"]
    U["UQ Math: CRC · Betting E-Process · ShapeEarlyStopper · Router"]
    L["Unified Mechanical Linter: KP01-07 · ML01-10 · LL01-05 · redact_secrets"]
  end

  subgraph AD["Thin Adapter Boundary"]
    PY["adapters/python/adapter_bridge.py<br/>Triton / TileLang / PyTorch / CUDA / synthetic"]
  end

  F --> Q --> PY
  GO <-->|"karsi-ipc/v1 (JSON-lines, zero CGO)"| RS
  M -->|"mandatory write gate"| L
  R -->|"3-arm replay outside $HOME"| M
  MCP --> F
  MCP --> M
  MCP --> Q
```

## Quickstart

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi

# 1. Build & test Rust deterministic core (karsi-verify)
cargo build --bin karsi-verify
cargo test --workspace
cargo run --quiet --bin karsi-verify -- selftest

# 2. Build & test zero-CGO Go control plane (kernel-agent-rsi)
CGO_ENABLED=0 go build -o bin/kernel-agent-rsi ./cmd/kernel-agent-rsi
CGO_ENABLED=0 go test ./...
./bin/kernel-agent-rsi demo

# 3. Legacy zero-GPU Python walkthrough & tests (parallel transition)
pip install -e .
python3 examples/sparse_attention_demo/run_demo.py
python3 -m unittest discover -s tests -v
```

## Why Go + Rust + 3-Layer Memory + RSI-Lint?

When cost-effective / smaller models drive iterative kernel search, prose rules are routinely skipped:
- **Mechanical Lint First (`karsi-verify lint`)**: Kernel static preflight (`KP01–KP07`), memory write gate (`ML01–ML10`), 11-column TSV ledger checks (`LL01–LL05`), and rule-based secret redaction (`redact_secrets`) sit in the mandatory execution path — never just in prompts.
- **3-Layer Provenance Memory (`internal/memory`)**: File-truth `episodes/` (L2 immutable JSONL + snapshots + SHA-256) back derived `notes/` (L1 Markdown with `sources:` validated by `memlint`) and a tight `index.md` (L0 injection budget). `recall` attaches verbatim L2 excerpts to L1 hits, and `regrade` re-evaluates historical `paired.json` artifacts non-destructively when oracle thresholds tighten.
- **Tiered Feedback Funnel (`internal/funnel`)**: `T0` static preflight rejects bad code before touching a GPU; `T1` reuses a baseline cache and `ShapeEarlyStopper` to drop slow candidates quickly; `T2` always runs a **fresh** process-isolated ABBA/BAAB paired benchmark.
- **RSI Enforcement Ladder & Shadow Gate (`internal/rsi`)**: Rules live at the strongest tier (`guard > lint > gate > prose`). Offline `dream` writes candidates to `staging/`, and `rsi gate` validates them inside an isolated sandbox **outside `$HOME`** with a mandatory `no_memory` control arm before `apply` (with `rollback` backup).

## Core Commands (Go + Rust)

```bash
# Rust deterministic verifier
karsi-verify selftest
karsi-verify lint kernel cand.py --policy templates/policy.json
karsi-verify lint memory note.md
karsi-verify lint ledger templates/EXPERIMENTS.tsv
karsi-verify roofline --measured-us 8.0 --flops 1e9 --bytes 4e6 --peak-gflops 1000 --bandwidth-gbps 1000

# Go control plane
kernel-agent-rsi selftest
kernel-agent-rsi demo
kernel-agent-rsi memory append --root .karsi-memory --id exp1 --family load-width --verdict GAIN --summary "..."
kernel-agent-rsi memory verify --root .karsi-memory
kernel-agent-rsi memory note --root .karsi-memory --slug vec4 --file note.md --strict-sources
kernel-agent-rsi memory recall --root .karsi-memory --query "vec4"
kernel-agent-rsi memory regrade --root .karsi-memory --oracle-version oracle-v2 --floor-pct 1.0
kernel-agent-rsi screen --control base.json --candidate cand.json --cases 1,2,3 --adapter examples/sparse_attention_demo/synthetic_adapter.py --cache-file .karsi-cache.json
kernel-agent-rsi queue status --dir .karsi-queue
kernel-agent-rsi rsi enforcers --root .karsi-memory
kernel-agent-rsi mcp --root .karsi-memory --queue-dir .karsi-queue
```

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
