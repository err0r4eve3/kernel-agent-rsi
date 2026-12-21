# Autonomous Evolution Rounds: v0.7–v0.9 (Slow Self-Hosted LLM + MACA/Warp64 + FlashMLA/DSA)

Status: Completed | Date: 2026-12-22 | Base: v0.6 (`7e96186`)

## Goal
Run 3 autonomous research -> implement -> fix -> evolve rounds to elevate `kernel-agent-rsi` (zero Python, zero CGO, zero third-party Go deps, strict compliance) for running very slow self-hosted OpenAI-compatible models (e.g. GLM-5.3) on DeepSeek FlashMLA / DSA attention operators across MACA/CUDA/ROCm.

## Round Summary

### Round 1 (v0.7): Correctness Fixes & Hardware-Grounded Diagnostics
- Fixed C/CUDA `#` preprocessor stripping bug in `crates/karsi-core/src/lint.rs` (`strip_comments_and_strings_for_lang`) so `#include <fstream>` and `#pragma GCC optimize` are caught by `KP09`/`KP10`.
- Added `KP11` (warp64 32-lane mask hazard), `KP12` (warp64 shuffle width), `KP13` (divergent barrier risk), and `KP14` (attention `expf`/half-accum hints) with `target_warp_size` & `strict_portability`.
- Upgraded `crates/karsi-core/src/profiler.rs` + `internal/profiler/{ncu.go,mcprofiler.go}` for stall-reason (`long_scoreboard`, `barrier`, `short_scoreboard`/bank conflict, `math_pipe`/`sfu`, `not_selected`), `l2_hit_pct < 50%`, and `wave_life_cycles` lever routing.
- Added `agprs` parsing, `diff_compiler_resources` (VGPR/SGPR/AGPR/smem/spill/occupancy deltas), and `diagnose_numerical_failure` (7 failure classes) in `crates/karsi-core/src/diag.rs`.
- Upgraded `oracle::attention_roofline` with FP8 NoPE + BF16 RoPE + 4B/128 scale bytes, Split-KV partial `(O, LSE)` overhead, `gather_amplification`, `wave_efficiency`, and `suggested_num_splits`.
- Wired IPC, `verify.Client`, `adapter/gpu_exec.go`, `funnel`, CLI (`diag resource-diff`, `diag numerical`), and MCP (`diag_resource_diff`, `diag_numerical`).

### Round 2 (v0.8): Slow-LLM Supercharger & Zero-LLM Local Evolution
- Stabilized `TestClientTimeoutKillsHungWorkerProcessGroup` timeout flake.
- Added collapsed-whitespace fallback in `internal/patch/patch.go` and created `internal/patch/evolve.go` (`ExtractOutline`, `ExtractErrorWindow`, `FormatFocusedSource`, LCS-hunk `RecombineDiffs`).
- Upgraded `internal/brief/brief.go` (`BuildStaticPrefix`, `ResourceDiffSummary`, `NumericalDiagSummary`) and `internal/search/proposer.go` (last-to-first multi-JSON extraction, APC-friendly prompt layout, pooled `http.Client`, `DisableThinkingOnRepair`, `ResponseFormatJSON`, `ThinkingBudget`/`RepairThinkingBudget`, `ExtraBody`, `CachedPromptTokens`).
- Fixed `Bandit.RecommendNext` `mixed[0]` infinite loop (`AttemptedMixed`/`MarkMixedAttempted`).
- Upgraded `internal/search/autotune.go` (`RegsParam` pruning, `BestVerdicts` propagation, IDW `surrogate` strategy).
- Upgraded `internal/search/orchestrator.go` (`CaseWorkloads` headroom, non-blind repair `ErrorWindow`, duplicate-T2 elimination after autotune, hardware-grounded MAP-Elites features, zero-LLM orthogonal crossover `A ⊕ B`, prefix-cache & crossover telemetry).
- Fixed `cmdOptimize` CLI flag override precedence via `fs.Visit` and added v0.8 flags.

### Round 3 (v0.9): Multi-GPU Pool, Real Compiled Verification, Templates & Docs
- Added `{device_index}` / `KARSI_DEVICE_INDEX` in `adapter/gpu_exec.go`, parallel device-pinned T1 autotune in `autotune.go`, and `--devices` in `cmdAutotune`/`cmdOptimize`.
- Added `karsi_router_variant_names` and `karsi_select_variant_name` in `RenderDispatchHeader`.
- Added 60+ point C11/C++17 router parity test (`router_c_crosscheck_test.go`) and real compiled C FlashMLA micro-kernel 4-stage E2E test (`real_c_mla_e2e_test.go`).
- Added compliant `examples/maca_adapter/{sandbox-bwrap.json,remote-ssh-worker.sh}`, upgraded `examples/flash_mla_playbook/`, added `kb/{wavefront64-portability.md,flash-mla-split-kv-lse.md}`, updated `README.md`, `README.zh-CN.md`, `skills/kernel-agent-rsi/SKILL.md`, and `STATUS.md`.

## Verification Gates
- `make build && make test && make test-race && make check` exit 0.
- `./bin/kernel-agent-rsi leak-check .` reports `hit_count: 0`.
