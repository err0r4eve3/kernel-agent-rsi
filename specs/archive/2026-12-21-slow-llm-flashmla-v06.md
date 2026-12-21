# Slow-LLM Autonomous Engine & DeepSeek FlashMLA/MACA (v0.6)

Status: In Progress | Date: 2026-12-21 | Base: v0.5 (`fbdfdde`)

## Goal
Extend `kernel-agent-rsi` (zero Python, zero CGO, zero third-party Go deps) into an autonomous optimization engine tailored for very slow self-hosted OpenAI-compatible LLMs over SSE endpoints targeting DeepSeek Flash (FlashMLA / FlashAttention / DSA sparse attention) across MACA, CUDA, and ROCm via compliant external specs.

## Non-Goals
- No hardcoded undisclosed vendor hardware parameters, internal SDK bindings, private hostnames, confidential data, or embedded API keys.
- No duplicate packages alongside v0.5 `internal/search`, `internal/kb`, `internal/bench`, or `internal/queue/pool`.
- No weakening of existing oracle, verdict, preflight, or memory lint checks.

## Deliverables
1. **Rust Core (`crates/karsi-core`) & Go Client (`internal/verify`)**:
   - `oracle::attention_roofline` (`flash_mla` / `flash_attn` / `sparse_attn`) + IPC `"attention_roofline"`.
   - `diag::parse_compiler_diag` (ptxas + Clang/LLVM/HIP/MACA resource lines + deduplicated <=15-line error digest) + IPC `"parse_compiler_diag"`.
   - Enhanced `"route_fit"` returning per-shape `selected_arms` & portfolio speedups + IPC `"route_select"`.
2. **Surgical Patch (`internal/patch`) & Compressed Brief (`internal/brief`)**:
   - Exact/trimmed `SEARCH/REPLACE` blocks, `EditOp`, `ParamOverrides` (`{{KEY}}`, `#define`, `constexpr`, `/* KARSI_PARAM:KEY */`), comment/string-aware delimiter balance check, atomic file write.
   - Single-turn byte-capped Markdown context pack (`<= MaxBytes`, default 3600) prioritizing guardrails, bottleneck, and bandit directive over provenance snippets.
3. **Slow-LLM & FlashMLA Upgrades (`internal/search`)**:
   - `proposer.go`: SSE streaming with sliding `ChunkTimeout`, `reasoning_content` + `<think>` extraction, resilient JSON/`SEARCH/REPLACE`/batch/`TuneSpace` parser, optional no-key local self-hosted endpoints.
   - `archive.go` + `portfolio.go`: `PerCaseBest` specialist portfolio, atomic save/load, UCB1 `Bandit` scheduler respecting `CLOSED_REFUTED` & `MixedEffectHit`, `SynthesizeDispatchRouter` + C++ `dispatch_router.h` codegen.
   - `autotune.go`: static hardware feasibility pruning (`ArchSpec`) + multi-fidelity T1->T2 top-K promotion.
   - `orchestrator.go`: async producer-consumer `PrefetchDepth`, surgical patch/batch/in-loop autotune, `ParseCompilerDiag` bounded reflector, periodic `rsi dream->gate->apply`, checkpoint resume, and slow-LLM telemetry.
4. **CLI (`cmd/kernel-agent-rsi`) & MCP (`internal/mcp`)**:
   - `brief`, `patch`, `diag compiler`, `bench attention-roofline`, `bench router-fit --emit-header`, upgraded `autotune` & `optimize --config`.
   - MCP tools: `context_pack`, `apply_patch`, `attention_roofline`, `diag_compiler`, `router_fit`.
5. **Compliant Templates & Docs**:
   - `kb/`: FlashMLA decode/prefill, DSA sparse attention, slow-LLM workflow cards.
   - `examples/maca_adapter/` & `examples/flash_mla_playbook/` (strictly public/placeholder values).
   - Updated `README.md`, `README.zh-CN.md`, `docs/architecture.md`, `docs/decisions.md`, `skills/kernel-agent-rsi/SKILL.md`, `STATUS.md`.

## Verification Gates
- `make build && make test && make test-race && make check` all exit 0.
- `internal/search/slow_llm_e2e_test.go` passes under `-race` with local slow SSE `httptest.Server` (reflector recovery, mixed-effects batch specialists, zero-LLM-turn multi-fidelity autotune, portfolio router + C++ header, L2 integrity, RSI dream->gate->apply outside `$HOME`).
- `./bin/kernel-agent-rsi leak-check .` reports `hit_count: 0`.
