# Architecture & Verdict Math

`kernel-agent-rsi` separates **search** (the agent proposing single-variable kernel edits) from **measurement & verification** (the deterministic harness accepting or rejecting evidence).

## 1. Two-Loop Control

- **Inner loop** (`closed-index` -> `preflight` -> `paired` -> `oracle` -> `ledger`/`freeze`): runs fast, single-variable experiments against an explicit `--control` parent.
- **Outer loop** (`evaluator hardening`): whenever a real bug slips past checks or noise causes a misread, the fix goes into the evaluator script itself — never just a prompt reminder. Any relaxation of correctness criteria requires explicit human approval.

## 2. Process Isolation & Balanced Scheduling

Loading two GPU kernel modules in one process can shift device-code layout, allocator placement, and cache behavior. `internal/adapter` isolates every preflight and timing measurement in its own OS process group (`Setpgid`) with `-pgid` `SIGKILL` timeout cleanup, carrying:

- One source file, hashed to SHA-256.
- One dedicated compilation cache directory (`cache-<sha16>`).
- One target case.
- A preflight native-code identity check compared against every timing subprocess.

Processes execute in a balanced ABBA/BAAB sequence (`balanced_order(procs)` repeating `[0, 1, 1, 0, 1, 0, 0, 1]`). If a subprocess dies with `SIGKILL` (`-9`/`137`) from an external cgroup OOM event, it retries once in a fresh process.

## 3. Cold-Flush & Environment Guards

When `timing_mode="cold"`, every timed sample must be preceded by a completed L2 flush (`flush_bytes`, default 256 MiB). The worker records `pre_call_flushes` and `samples`; the verdict engine rejects any mismatch with `CHECK_MEASUREMENT`.

Immediately before and after each timed process's sample loop, `GpuMonitor.read_usage()` records integer utilization into `kernel-agent-rsi-env/v1`. Both endpoints must be `0`. Any non-zero reading, parse failure, or subprocess error preserves raw samples on disk and forces `CHECK_MEASUREMENT`.

Supported backends: `nvidia-smi`, `rocm-smi`, `mx-smi`, `noop`, and `mock`.

## 4. 7-State Paired-Difference Verdict Order

For each pair `(ctrl_i, cand_i)`:

```text
reduction_i = 100 * (1 - cand_i / ctrl_i)
mean_red    = mean(reduction_1 ... reduction_n)
margin      = max(floor_pct, sigma_mult * stdev(reduction) / sqrt(n))
```

Defaults: `floor_pct = 0.5%`, `sigma_mult = 3.0`, `min_pairs = 3`.

Checks run strictly in this priority order:

1. Valid positive finite timing pairs.
2. Cold-flush protocol (when `timing_mode == "cold"`).
3. Per-process environment guard (`before_percent == 0` and `after_percent == 0`).
4. Source, cache isolation, and native binary identity (unchanged between preflight and timing; distinct for distinct sources unless case is explicitly declared unchanged).
5. Same-source A/A sanity check (`|mean_red| > margin` -> `CHECK_MEASUREMENT`, else `CONTROL_ONLY`).
6. Correctness flag (`correct is True`, else `INCORRECT`).
7. Explicitly unchanged control path -> `CONTROL_ONLY`.
8. Schedule-half or cross-run opposing significant signs -> `NOISY`.
9. Sample count `< min_pairs` or `|mean_red| <= margin` -> `INCONCLUSIVE`.
10. `mean_red > margin` -> `GAIN`; `mean_red < -margin` -> `REGRESSION`.

`INCONCLUSIVE` means "not detected" — never "gain" and never proof that a mechanism family is dead.

## 5. Mutation-Hardened Oracle & Physical Byte Floor

`crates/karsi-core/src/oracle.rs` protects correctness in four orthogonal ways:

1. **Multi-scale inputs**: high-variance inputs (e.g. `scale=1.0`) prevent nearly-uniform softmax scores from hiding missing Q/K computations.
2. **Output poisoning**: fills the output buffer with `NaN` before every invocation to catch partial or skipped writes.
3. **Same-address rewrite + algebraic probe**: keeps buffer pointers identical across fixtures, verifies inputs remain bit-exact, checks returned object identity, and optionally runs an exact algebraic linearity check (such as negating `V` expecting exact `-reference`).
4. **Mutant audit**: runs the checker against built-in mutants (`zero_output`, `partial_write`, `cross_call_cache`, `mutate_input`) plus caller-supplied domain mutants. The oracle passes only if the reference passes and 100% of mutants are killed.

The physical byte-floor gate checks:

```text
transfer_us = required_bytes / (copy_bandwidth_gbps * 1e3)
floor_us    = max(launch_floor_us, launch_floor_us + transfer_us)
suspicious  = measured_us < floor_us * (1 - tolerance)
```

Anything faster than `floor_us * (1 - tolerance)` is flagged `SUSPICIOUS_TOO_FAST` to catch dropped memory reads immediately.

## 6. Low-Entropy Artifacts & Resumable Runner

- `VERDICT.md`: compact Markdown table so agents read verdict lines instead of dumping megabytes of logs.
- `EXPERIMENTS.tsv`: append-only 11-column log guarded by `ledger-lint`.
- `closed-index`: deduplication search and `mechanism_family x case` coverage matrix (`memory closed-index`, plus `memory mixed-effects`).
- `runner`: pure-Go resumable job runner (`internal/runner`) freezing inputs with SHA-256 into `source-manifest.json`, supporting `local` and `ssh` transports, exiting `75` (`DEADLINE_REACHED`) on `follow --timeout` without killing the job, and checking input immutability during `collect`.
- `FREEZE.json` + `SHA256SUMS`: binds final source, verification artifacts, and receipts.

## 7. Optional Pre-GPU UQ Pruning & Routing

When GPU budget is tight, deterministic Rust primitives in `crates/karsi-core/src/uq.rs` sit between static preflight and paired benchmarking: feedback-isolated elite context (`EliteArchiveContext`), monotone Conformal Risk Control (`ConformalRiskCalibrator`), anytime-valid drift monitoring (`BettingEProcessMonitor`), paired multi-shape early stopping (`ShapeEarlyStopper`), and budgeted dispatch routing (`fit_router`). See [docs/uq-pruning.md](uq-pruning.md) for guarantees and assumptions.

## 8. Go + Rust Control Plane, 3-Layer Memory & RSI-Lint Loop (v0.3, Zero Python)

To eliminate dual-language drift and prevent weak/fast agent models from bypassing prose rules, v0.3 consolidates the entire codebase into a zero-CGO, zero-Python Go control plane (`cmd/kernel-agent-rsi`, `internal/*`) coupled via versioned JSON-lines IPC (`karsi-ipc/v1`, with timeout and process-group kill) to a single deterministic Rust core (`crates/karsi-core` -> `karsi-verify`), cross-checked via `testdata/golden_vectors.json`:

- **Rust `karsi-verify`**: 7-state verdict engine (with optional Bonferroni FWER scaling) + `regrade_diff`, two-sided Variant Zoo oracle (`quantile_error_check`, `cosine_and_scale_check`, `kl_divergence`, `byte_floor_check`, `roofline_check`), pure-Rust UQ primitives, rule-based `redact_secrets`, native `leak-check`, and lexer-based unified linter (`KP01–KP08` kernel preflight catching comment-in-string truncation and dynamic evasion, `ML01–ML10` memory write gate, `LL01–LL05` ledger lint).
- **Go `internal/memory`**: file-truth 3-layer store — L2 immutable append-only `episodes/episodes.jsonl` (+ snapshots & SHA-256), L1 `notes/*.md` (`notes.lock` + Rust `memlint` write gate), L0 `index.md` (budget & dead-link checked), rebuildable pure-Go BM25 inverted index protected by cross-process `flock` (`recall` attaches verbatim L2 excerpts), and non-destructive `regrade`.
- **Go `internal/funnel` + `internal/adapter` + `internal/queue` + `internal/mcp`**: `T0 -> T1 (baseline cache + ShapeEarlyStopper) -> T2 (fresh isolated ABBA/BAAB)` funnel with optional `MonitorLoss` drift alarm, pure-Go `adapter-synthetic` and process-isolated `adapter-cmd` (plus Go GPU monitors `nvidia-smi`/`rocm-smi`/`mx-smi`/`noop`/`mock`), POSIX `flock` single-GPU FIFO queue (at most 1 `RUNNING` job), and low-entropy stdio MCP server.
- **Go `internal/rsi`**: monotonic rule-to-enforcer registry (`guard > lint > gate > prose`), offline `dream` staging with unified diff, `rsi gate` running 3-arm replay (`baseline`, `candidate`, `no_memory`) strictly **outside `$HOME`**, and `apply`/`rollback` backups.

## 9. Official Public Profilers & Competition-Hardened Guards (v0.4)

- **Rust `crates/karsi-core/src/profiler.rs` (`analyze_profile`, `karsi-profile/v1`)**: external `--arch-spec` injection (no hardcoded unpublished hardware specs), 3-limit occupancy (`threads`, `registers`, `shared_mem`) reporting `resident_threads_per_cu` and single-wave criterion (`waves <= 1.0`), explicit `partial_upper_bound` coverage self-reporting when any limit is missing, `mcprofiler_fixed_window_total_cycles` trap warning, bottleneck -> lever/anti-pattern routing, and automatic `byte_floor`/`roofline` checks.
- **Go `internal/profiler`**: zero-Python, process-group-isolated drivers and offline `--parse-file` parsers for `ncu`, `nsys`, `mcprofiler`, `rocprofv3`, and `custom` templates, archiving raw reports to L2 `blobs/<id>/profile.raw`.
- **Fail-closed v0.4 guards**: `verdict.rs` rejects missing/blank `control_native_signature` or `candidate_native_signature` as `CHECK_MEASUREMENT`; `adapter/gpu_exec.go` refuses missing compile artifacts and never fabricates cold `pre_call_flushes`; `adapter/host_guard.go` blocks compile/bench/queue launches when host memory or runnable procs breach thresholds; `funnel` writes `VERDICT.md`, supports `--compile-only` impact-radius diffs, and exposes `--allow-identical-cases`.
- **Priced coverage tooling (`internal/memory/coverage.go`)**: `memory closed-index` (`mechanism_family x case`, merging L2 episodes and optional 11-column TSV without closing `INCONCLUSIVE`) and `memory mixed-effects` (surfaces cross-case `GAIN + REGRESSION` candidates for shape-gated dispatch).

## 10. Slow Self-Hosted LLM Engine & FlashMLA/DSA Tooling (v0.6)

- **Analytical attention Roofline (`oracle::attention_roofline`)**: models `flash_mla` (shared compressed KV latent per token), `flash_attn`, and `sparse_attn` (top-k + 4-byte index loads) against external `ArchSpec` to classify `decode_memory` vs `prefill_compute` vs `launch_bound` and compute `headroom_us`.
- **Generic compiler digest (`diag::parse_compiler_diag`)**: parses `ptxas` plus Clang/LLVM/HIP/MACA (`VGPR`/`SGPR`/`MTReg`/`LDS`/`Scratch`) resource lines, strips C++ template instantiation noise, and deduplicates top actionable errors into a <=15-line digest.
- **Surgical edits (`internal/patch`) & byte-capped brief (`internal/brief`)**: applies `SEARCH/REPLACE`, `EditOp`, and `param_overrides` (`{{KEY}}`, `#define`, `constexpr`, `/* KARSI_PARAM:KEY */`) with comment/string-aware delimiter checks; packs directive, `CLOSED_REFUTED` guardrails, mixed-effects clues, bottleneck, and trimmed provenance into a strict `<= MaxBytes` brief.
- **Slow-LLM orchestrator (`internal/search`)**: SSE streaming with sliding `ChunkTimeout`, `reasoning_content`/`<think>` separation, batch proposals, zero-LLM-turn static-pruned multi-fidelity `RunAutotune` (`T1Only` -> Top-K fresh `T2`), `PrefetchDepth` producer-consumer overlap, UCB1 `Bandit` scheduler, `PerCaseBest` specialist portfolio, checkpoint save/load, periodic `rsi dream->gate->apply`, and standalone C/C++ `dispatch_router.h` codegen via Rust `route_fit`.
