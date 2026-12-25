# 双预算曲线加固、残差抢救修复与停滞期异质旧父代回溯

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

`origin/main`（`e92e60a`）已合入 `62e5cad` 的 `budget_ancestry.go` 与 `residual_hints.go`，但存在四处实测缺口：`computeSessionTokenLedger` 缺乏跨机绝对日志路径回退且 `CompareDualBudgetArms` 缺 GPU 秒数与后期 1/3 增益占比；`AuditLedgerPaths` 未自动汇总 `MultiBudget`；`ExportDatasetArm` 在 `len(keepGrp)==0 && len(rescued)>0` 时误丢单例正向 `GAIN` 且未排除 `:root`；`CampaignService` 仍缺少停滞期异质旧父代回溯（`ArchivePivot`）与零 `GAIN` 在线残差诊断（`ResidualDiagnosis`）。

## 目标

1. 在 `L1 internal/datarsi`（`budget_ancestry.go`、`trajectory_audit*.go`）与 `L1 internal/harness`（`efficiency_gate.go`、`rsi_loop.go`）加固跨机日志回退、多 `result` 非覆盖累计、导出 `BilledEquivalentTokens`，并补齐 GPU 秒数与锚定 `min(1.0, firstScore)` 的 `LateThirdGainSharePct` 及自动 `MultiBudget`。
2. 在 `L1 internal/datarsi`（`residual_hints.go`、`offline_factory.go`）修复 `len(keepGrp)==0` 单例 `GAIN` 误丢、排除 `CONTROL_ONLY`/`:root` 行，并将残差组内全部合法失败尝试抢救为 `1:1 clean + hinted` 配对记录。
3. 在 `L1 internal/harness`（`live_surface.go`）与 `L3 internal/search`（`campaign_efficiency.go`、`archive_pivot.go`、`campaign_service.go`、`campaign_hints.go`）接入 `HintPolicy.StagnationPivotTurns`、计费等价 Token 统计、停滞期 `ArchivePivot` 与零 `GAIN` 在线 `ResidualDiagnosis`（复用 `datarsi.TeacherDiagnosis`，经 `hint_watermarks.json` 节流）。
4. 在 `L4` 端到端测试 `CampaignService.Next`/`Submit`，通过全量 `make check`（`A1–A8`、`C1–C12`）、历史账本 E1 回放及 RX 7900 XTX (`≤900s`) E2 ABBA 报告审计。

## 非目标

- 在 `internal/datarsi` 新增与 `budget_ancestry.go` / `residual_hints.go` 重叠的平行文件或类型。
- 在本仓实现 GPU 端 RL 权重微调训练器或跨预算早停砍掉 GPU 战役。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：SQLite 持久化归属 `internal/store`，工具面归属 `internal/tools` 与 `internal/mcp`，子进程隔离归属 `internal/proc`，出站 LLM 网关归属 `internal/gateway`，跨进程调度锁归属 `internal/scheduler`，探针归属 `internal/probe`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面、`C12` 主入口 `SurfaceSpec`/`HintPolicy` 可达性契约与 `origin/main` 干净 worktree 隔离。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 直接加固 `62e5cad` 既有 `budget_ancestry.go` 与 `residual_hints.go` | 消除同仓平行实现与符号冲突，保持 `internal/datarsi` 单一真源 | 并行新增 `multi_budget.go`/`inscribe_residual.go`：违反单一规范面且产生重复维护 |
| `computeTrailingBarren` 用 `haveBest` + `accepted==true` 重置停滞计数 | 避免首个 `GAIN` 在 `gain_vs_baseline_pct<=0` 或缺省时误判停滞 | 固定 `bestGain := 0.0`：会漏重置负父代相对胜出的有效改进 |
| `ArchivePivot` 与 `ResidualDiagnosis` 均纳入 `throttleNextHints` 且同步更新 `NextStep` | 保证 `campaign_next` 去重节流一致且避免 `NextStep` 与推荐父代矛盾 | 绕过水位门控追加 `<hint>` 或仅在 `WinCases>0` 时改写 `NextStep` |

## 设计矩阵

| 目标 \ 设计参数 | P1 `datarsi/harness` 三预算加固与 `BilledEquivalentTokens` | P2 `datarsi` `GAIN` 保护与 `:root` 排除修复 | P3 `harness/search` `ArchivePivot` 与在线诊断闭环 | P4 端到端测试、全量门禁与 E1/E2 报告 |
|---|---|---|---|---|
| 1 跨机 Token 与三预算曲线 | X | | | |
| 2 残差抢救边界修复 | | X | | |
| 3 停滞回溯与在线诊断 | X | X | X | |
| 4 端到端验证与交付 | X | X | X | X |

## 验收标准

1. 当会话日志为跨机绝对路径或含多条 `result` 事件时，`computeSessionTokenLedger` 正确回退读取并累加；当两臂在 `K` 候选与 `T` GPU 秒数排序反转时，`CompareDualBudgetArms` 检出 `CandVsGPUFlippedPairs>0` 与基于 `min(1.0, firstScore)` 的 `LateThirdGainSharePct`，且 `AuditLedgerPaths` 自动填充 `MultiBudget`。验证：`go test ./internal/datarsi/... ./internal/harness/...`。
2. 当 `len(keepGrp)==0` 且组内同时存在单例 `GAIN` 与合法全败残差组时，`ExportDatasetArm(D_rewritten, RescueResidualHints=true)` 保留单例 `GAIN`、排除 `CONTROL_ONLY`/`:root` 行，并将残差组内全部合法失败尝试导出为隔离 `1:1 clean + hinted` 记录。验证：`go test ./internal/datarsi/...`。
3. 当 `live_harness/hint_policy.json` 配置 `stagnation_pivot_turns=2` 时，`CampaignService.Submit` 与 `Next` 在 2 次合法失败后返回 `ResidualDiagnosis`（并节流重复 `<hint>`）、在获得 `GAIN` 后清除 `ResidualDiagnosis`，且在整体更优节点后出现 2 次停滞时将 `ArchivePivot` 与 `NextStep` 一致指向异质或分形状占优的旧节点。验证：`go test ./internal/search/... -run TestCampaignServiceEndToEndArchivePivotAndResidualDiagnosis`。
4. 当完成本地 `make check`（`A1–A8`、`C1–C12`、`gofmt`、`leak-check`）、统一 CLI 的 E1 历史账本审计与 RX 7900 XTX (`≤900s`) E2 ABBA 报告审计时，全部命令零失败退出。验证：`make check` 与 `python3 ~/.claude/scripts/research-report-audit.py scratch/2026-12-25-dual-budget-inscribe/report.md`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：加固 `budget_ancestry.go`、`trajectory_audit*.go` 与 `efficiency_gate.go` | 1 |
| M2 | P2：修复 `residual_hints.go` 与 `offline_factory.go` 单例 `GAIN`/`:root` 边界 | 2 |
| M3 | P3：接入 `StagnationPivotTurns`、`CampaignEfficiency` Token、`ArchivePivot` 与在线诊断及端到端测试 | 3 |
| M4 | P4：全量门禁、E1 统一 CLI 复验、盲审、归档并推送 `origin/main` | 4 |

## 待决定

- 无（按默认值执行）。
