# 分支统合收尾与白盒可归因模型主导搜索循环

状态：已交付　日期：2026-12-23　时间预算：1 个会话

## 问题

当前仓库尚留有未收口的孤岛分支资产（零 LLM 机械修复 `autofix`、编译后规范 ISA 去重 `isa_gate`）及 `ComputeWeightedSOL`/`EagleOptimizer.LoadFromStore` 等 0 调用断链；同时 `--use-tool-loop` 每 8 步销毁会话且由外环硬派父代，缺少模型自主选父代/触发扫参的白盒长循环，也没有逐步骤四维因果归因账本与一键排查视图。

## 目标

1. 收割 L0 `internal/patch` 零 LLM `AutoFix` 与委托 `internal/proc` 的 L1 `internal/funnel` 规范 ISA 去重门禁，接通 `ComputeWeightedSOL`/`LoadFromStore` 并清退重复死代码。
2. 落地四维因果归因账本（`attribution.jsonl`：事前因果三元组、静态 ISA/硬件差分、四档分桶延迟与 SOL 差分、耗时/拦截明细）、知识条目命中率回写 `internal/store` 与逐 Hunk 消融净贡献定价。
3. 在 L3 `internal/search` 落地 `--orchestrator-mode agent` 模型主导白盒循环（经 `internal/gateway` 通信、复用 `internal/tools` 与 `internal/scheduler`，支持 `list_archive`/`checkout_parent`/`sweep_knobs`/`promote_candidate` 与停滞 Epoch 重置）。
4. 完成 L4 `cmd/kernel-agent-rsi` 接线、新增 `cmd/karsi-ctl explain` 因果瀑布排查命令并通过全套仓内门禁。

## 非目标

- 不绕过或弱化 `confirmChampion` 独立进程 8-proc ABBA 终审与 Rust `karsi-core` T0/Oracle 硬门禁。
- 不引入 Python 控制面或 CGO，不重写 `internal/probe` 硬件采样协议。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：`internal/proc`、`internal/store`、`internal/probe`、`internal/tools`、`internal/gateway`、`internal/scheduler`（读自 `CLAUDE.md` 与 `docs/arch-contract.json`）。
- 维持 `CGO_ENABLED=0`（允许纯 Go `modernc.org/sqlite`）与现有 `OptimizeConfig`、MCP `tools/list` 及 CLI 参数向后兼容（读自 `cmd/kernel-agent-rsi/optimize_config_test.go`、`internal/mcp/mcp_test.go`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 工具参数强制携带 `parent_id`+`hypothesis`+`evidence_refs` 并由 Go 写 `attribution.jsonl` | 从协议边界锁死因果链，无需靠模型自觉写文本总结 | 纯自由聊天循环：多处混改后无法归因和回写经验命中率 |
| `isa_gate` 反汇编子进程统一委托 `internal/proc.RunIsolated` | 遵守 A4/A7 单一进程组隔离边界，杜绝平行 `os/exec` | 原样照搬旧分支直调 `exec.Command`：违反 `docs/arch-contract.json` |
| 保留现有 `sequential`/`pipelined`/`plan-execute` 并新增 `agent` 模式 | 零回归风险且支持同预算真机 A/B 对照 | 直接删掉旧外环模式：破坏既有回归基线与对照能力 |

## 设计矩阵

| 目标 \ 设计参数 | P1 原语收割与死码清理 | P2 四维归因与消融定价 | P3 模型主导白盒循环 | P4 CLI 与 explain 视图 |
|---|---|---|---|---|
| 1 原语收割与死码清理 | X | | | |
| 2 四维归因与消融定价 | X | X | | |
| 3 模型主导白盒循环 | X | X | X | |
| 4 CLI 与 explain 视图 | X | X | X | X |

## 验收标准

1. 当输入含 64-lane 掩码/缩进机械错误或编译出相同规范 ISA 二进制时，系统自动完成零 LLM 预修复并在 `funnel` 检出 `isa_noop` 短路且 `arch_lint` 零违规。验证：`go test -race ./internal/patch/... ./internal/tools/... ./internal/funnel/... && ./scripts/arch_lint.sh`。
2. 当候选经过评测或 Dropout 消融时，系统写入含因果三元组、静态资源差分、四桶 SOL 得分与逐 Hunk 净贡献百分比的 `attribution.jsonl` 并向 `internal/store` 回写引用条目反馈。验证：`go test -race ./internal/search/... ./internal/campaign/... ./internal/evo/...`。
3. 当启用 `--orchestrator-mode agent` 时，系统允许模型调用 `list_archive`/`checkout_parent`/`sweep_knobs`/`promote_candidate` 自主推进血缘、在连续停滞时触发 Epoch 重置并以独立进程 `confirmChampion` 收尾。验证：`go test -race ./internal/search/... -run TestAgentMode`。
4. 当运行 `karsi-ctl explain --run-dir <dir>` 及全套门禁时，系统输出血缘瀑布、证据命中、消融净贡献与耗时拆解且所有门禁零失败。验证：`go test -race ./cmd/... && ./scripts/real_boundary_audit.sh && make check && make test && make test-race`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 收割 `autofix.go`/`isa_gate.go`、接通 `ComputeWeightedSOL`/`LoadFromStore`、清理旧 worktree 与重复死代码 | 1 |
| M2 | 实现 `attribution.jsonl` 四维因果账本、分桶 SOL 归因、`store` 命中回写与逐 Hunk 消融定价 | 2 |
| M3 | 实现 `--orchestrator-mode agent` 模型主导白盒循环与停滞 Epoch 重置 | 3 |
| M4 | 接线 CLI、`karsi-ctl explain`、独立子代理对照审查、归档与全门禁交付 | 4 |

## 待决定

- 无（已确认直接完成全部里程碑并交付）。
