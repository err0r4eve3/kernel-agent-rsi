# P1：AMDGPU 元数据解析、KernelSeek 平台期追问与可选网关能力

状态：已交付　日期：2026-12-23　时间预算：1 个会话

## 问题

Batch 0 实测与调研审计确认三项 P1 缺口：`crates/karsi-core/src/diag.rs` 不识别 ROCm `.amdgpu_metadata` 字段且未联立 `private_segment_fixed_size > 0` 判溢出，`profiler.rs` 无可选 VGPR 分配粒度/工作组 LDS 上限建模；`internal/brief` 与 `internal/search` 缺少针对平台期、尾形退化、寄存器见底的 10–35 Token 条件化追问；`internal/gateway` 缺少可选的 `cache_salt`、`structured_outputs.structural_tag`（400 自动剥离）与 `WarmPrefix` 单出口预热。

## 目标

1. 在 `crates/karsi-core` 支持 `.amdgpu_metadata` / `llvm-readelf --notes` 字段聚合与 `private_segment_fixed_size > 0` 溢出判据，并在 `ArchSpec`（Rust + Go）新增向后兼容的可选 `reg_alloc_granularity` 与 `max_shared_mem_per_workgroup_bytes`。
2. 在 L1 `internal/brief` 新增 5 类触发条件的 `KernelSeek` 紧凑追问选择器，仅拼入动态 `brief.Build` 尾部（严禁污染 `StaticPrefix`）。
3. 在 L2 `internal/gateway` 新增可选 `CacheSalt`、`StructuralTag`（含 400 自动剥离缓存）与 `WarmPrefix`（`max_tokens: 1, stream: false`），并由 L3 `internal/search` 按开关接线。
4. 通过 Rust `cargo test`、Go `make test` / `make test-race` 及 `make check`（含 `arch_lint.sh`、`real_boundary_audit.sh`、`leak-check`）。

## 非目标

- 不启用并发多分支 `SpecGen` 或修改远端 vLLM/SGLang 推理引擎。
- 不修改 `examples/profilers/arch_rx7900xtx.json` 默认值（待单独校准）。
- 不在本规格内合入 `feat/hardware-memory` / `feat/wt-edit-and-fix` / `feat/wt-profiler-and-gate` / `feat/wt-gpu-filler`（另有收割矩阵）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范面：`internal/gateway`（唯一出站 LLM HTTP 出口）、`internal/brief`、`internal/search`（读自 `docs/arch-contract.json` 与 `CLAUDE.md`）。
- 保持 `CGO_ENABLED=0` 与零 Python 控制面；所有新增 `ArchSpec`、`RoleProfile`、`OptimizeConfig` 字段均可选且零值保持既有行为。
- 禁止在本仓主工作区未提交 R4 改动上直接操作；本规格与代码仅在隔离 worktree 提交。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `reg_alloc_granularity` 作为 `ArchSpec` 可选字段而非硬编码 | 避免把未验证架构假设写死到跨后端公式中，零值完全向后兼容 | 硬编码 24-VGPR：会算错 CUDA/CDNA/MACA 占用率 |
| `KernelSeek` 追问仅放动态 `brief.Build`，不进 `StaticPrefix` | 保护跨 Episode 前缀 KV Cache 命中率 | 拼进 `system` prompt：每次平台期切换都会击穿前缀缓存 |
| `structural_tag` / `cache_salt` / `WarmPrefix` 默认关闭且走 400 剥离 | 内网经 LiteLLM 异构代理接入，不保证支持 vLLM 专有字段 | 无条件默认发送：可能在异构网关触发 400 或拖慢并发 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `karsi-core` + `verify` | P2 `internal/brief` | P3 `internal/gateway` | P4 `internal/search` |
|---|---|---|---|---|
| 1 元数据解析与可选粒度 | X | | | |
| 2 条件化追问选择器 | | X | | |
| 3 可选网关透传与预热 | | | X | |
| 4 外环接线与全仓门禁 | X | X | X | X |

## 验收标准

1. 当 `parse_compiler_diag` 输入含 `.amdgpu_metadata` 且省略 `.vgpr_spill_count` 但 `.private_segment_fixed_size: 128` 时，系统判定 `has_spills=true` 且 `spill_bytes=128`；当 `reg_alloc_granularity=24` 且 `regs=97` 时，占用率按 `120` 分配寄存器计算。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml`。
2. 当 `PlateauTurns>=2` 或存在尾形退化/寄存器触底/重复失败/反常加速时，`SelectDiagnosticQuestion` 返回 1 条简洁追问且 `StaticPrefix` 字节级不变。验证：`go test -race ./internal/brief/... ./internal/search/...`。
3. 当配置 `CacheSalt` 或 `StructuralTag` 时，网关透传对应字段并在后端返回 HTTP 400 时自动剥离缓存；`WarmPrefix` 发出 `max_tokens=1, stream=false` 请求。验证：`go test -race ./internal/gateway/...`。
4. 当执行全仓验证时，`make test && make test-race && make check` 全部通过且 `leak-check` 0 命中。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `diag.rs` `.amdgpu_metadata` 解析与 `profiler.rs`/`verify` 可选字段 | 1 |
| M2 | `internal/brief/questions.go` 与 `search` 平台期追问接线 | 2 |
| M3 | `internal/gateway/llm.go` 可选字段、`WarmPrefix` 与 `search` 接线 | 3 |
| M4 | 全仓测试、门禁、归档与决策记录 | 4 |

## 待决定

- 无（用户已拍板 `123`，按推荐默认值在隔离 worktree 落地）。
