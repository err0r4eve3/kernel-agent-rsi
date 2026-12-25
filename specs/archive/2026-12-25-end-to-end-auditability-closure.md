# 全链路逻辑闭合与端到端可审计性加固

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 2 小时）

## 问题

对 `origin/main`（`896c50b`/`40618bf`）与 4 份真机 `campaigns.db` 的交叉审查证实 6 条核心逻辑链存在语义断层：封存仅写启动瞬间文件（漏封候选源码、`workloads.json`、`report.json` 及相对路径 C600 适配器，且 0 行静默放行）、`RestoreParent` 与多父 `Sweep` 缺血统落账、`confirm` 漏 `parent_sha256`、0 提交战役误关为 `finished`、`reviews` 恒为 0；`gateway` 审计事件仅存内存、会话取消漏写 `sessions.jsonl` 且重跑截断 `00N.log`、`budget_ancestry` 漏算 Codex `cached_input_tokens`；Worker 异常死亡遗留悬挂 `scheduler_jobs`、`Stop` 误计 `infra`/`gpu_ms`、`probe_events` 无 `campaign_id` 且默认跳过预检；`datarsi` 多步树被切碎为 `TurnIndex=1`、`process_credit` 未落库消费、十余处 `_ =` 静默吞错、收盘改写共享 `verifier_rules.json` 炸毁并行封存、`ratchet_pool.json` 只写不读且 `xcore1500` 漏架构映射。

## 目标

1. 在 `L0`（`internal/store` Schema 12、`internal/kb`、`internal/probe`、`internal/proc`）建立离线源码镜像表 `campaign_sources`、工作区恢复事件表 `campaign_workspace_events` 与跨表审计列，修复 `VerifySealedManifests` 空集放行、`xcore*` 架构召回、`ratchet_pool.json` 消费、行缓冲 `Tee` 与心跳存活判定。
2. 在 `L1/L2`（`internal/adapter`、`internal/funnel`、`internal/campaign`、`internal/datarsi`、`internal/gateway`、`internal/scheduler`）补齐适配器脚本封存与 `WorkloadReport` 字段、T1 编译日志缓存、Worker 停止/死亡下的 `void` 与 `scheduler_jobs` 收口、网关审计 JSONL 落盘、Codex 缓存 Token 单一计量真源、多步 `TurnIndex` 回溯及 `process_credit` 落库消费。
3. 在 `L3`（`internal/search`、`internal/mcp`、`internal/tools`）锁死战役级 `harness`/`verifier_rules` 隔离快照、分阶段封存源码与报告、补齐 `RestoreParent`/`Sweep` 多父血统与 `confirm` `ParentSHA256`、修复 `eligibleForGateRetest` 真实 Schema、打通收盘 `ReviewClaim`/`ReviewStop` 与 `Dream->RunGate->Apply` 及无吞错摩擦记账，并提供 `CampaignService.Audit` 离线核验器。
4. 在 `L4` 与门禁层（`cmd/kernel-agent-rsi`、`scripts/`、`examples/maca_adapter`）实现会话启动预记账与防覆写日志、暴露 `campaign audit` 命令、对齐 C600 适配器契约，并在 `ast_boundary_check.go` 新增 `C13–C15` 机械审计门禁。

## 非目标

- 不引入外部守护进程或非纯 Go SQLite 之外的第三方运行时依赖。
- 不在公开仓库硬编码内网 C600 硬件未脱敏参数或私有路径。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：SQLite schema 与持久化归属 `internal/store`，探针归属 `internal/probe`，PGID 子进程与 `flock` 归属 `internal/proc`，工具面归属 `internal/tools`，LLM HTTP 网关归属 `internal/gateway`，槽位调度与收据归属 `internal/scheduler`。
- 兼容现有 Schema ≤11 的历史 `campaigns.db` 平滑自动迁移，保持 `CGO_ENABLED=0` 静态编译与 `A1–A8`/`C1–C12` 全部既有门禁通过。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `internal/store` 新增 `campaign_sources` 镜像表并隔离 `<campaign>/verifier_rules.json` | 单 `.db` 拷回即可离线还原冠军源码与血统 diff，且收盘规则演化不再破坏并行战役封存 | 仅靠磁盘 `sources/` 与全局共享规则文件：跨机拉账本易丢源码，并行收盘必触发 `ErrTampered` |
| 收盘统一执行 `ReviewClaim`/`ReviewStop`、`Dream->RunGate->Apply` 并把 RSI 错误记入 `campaign_frictions` | 消除 0 行 `reviews`、永久滞留 `staging/` 与 `_ =` 静默丢账 | 依赖人工运行侧车 `ctl review` / `rsi` 命令：实测 4 份真机账本全部漏跑 |
| 提供确定性 `campaign audit` 核验器加 `C13–C15` AST 门禁 | 从构建期与运行后双边界锁死读写闭环、跨包 Schema 一致性与错误显式记账 | 仅修单点 bug 不加门禁：后续迭代仍会引入只写不读文件或假 JSON 字段 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` Schema12与底座闭环 | P2 `L1/L2` 封存调度网关与归因 | P3 `L3` 战役全链路与Audit核验 | P4 `L4` 会话防丢账与C13-C15门禁 |
|---|---|---|---|---|
| 1 L0 Schema12与底座闭环 | X | | | |
| 2 L1/L2 封存调度网关与归因 | X | X | | |
| 3 L3 战役全链路与Audit核验 | X | X | X | |
| 4 L4 会话防丢账与C13-C15门禁 | X | X | X | X |

## 验收标准

1. 当打开历史或新建 SQLite 账本、对 `xcore1500` 检索 KB（含 `ratchet_pool.json` 淘汰项）、运行并发 `Tee` 与心跳探活时，Schema 12 迁移完整保留旧数据且空 `sealed_manifests` 报错，`xcore1500` 召回 MACA 卡并屏蔽淘汰项，`Tee` 不撕裂 JSON 行且失联 PID 不死锁。验证：`go test ./internal/store/... ./internal/kb/... ./internal/probe/... ./internal/proc/...`。
2. 当执行适配器封存解析、T1 缓存命中二次资源差分、Worker `Stop`/异常退出、网关代理请求、Codex 缓存日志计量与多步轨迹摄入时，C600 脚本入封、二次提交产出资源差分、`Stop` 记 `void` 且死亡 Worker 收口 `scheduler_jobs`、网关落盘 `AuditEvent`、双审计器 `BilledEquivalentTokens` 相等且多步轨迹 `TurnIndex` 递增并持久化 `process_credit`。验证：`go test ./internal/adapter/... ./internal/funnel/... ./internal/campaign/... ./internal/scheduler/... ./internal/gateway/... ./internal/datarsi/...`。
3. 当完整跑通含 `quick -> restore_parent -> score -> ablate -> sweep(synthesize) -> finish(confirm)` 的战役以及 0 提交空战役时，工作区恢复、多父血统、`confirm` `ParentSHA256`、隔离规则快照、分阶段封存、`reviews`、`Dream` 门禁应用及归因结算全部落账（0 提交标 `empty_no_submissions` 并记 friction），`campaign audit` 校验 100% 通过且篡改任一封存产物或断链样本必败。验证：`go test ./internal/search/... ./internal/mcp/... ./internal/tools/...`。
4. 当会话被取消并重启运行、运行 C600 Python 适配器测试及全仓真边界门禁（含新增 `C13–C15` 及其 `--selftest`）时，`sessions.jsonl` 不丢账且不覆写历史 `00N*.log`，全套测试、竞态、架构与防泄漏门禁退出码为 0。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 `internal/store` Schema 12、`internal/kb`、`internal/probe`、`internal/proc` | 1 |
| M2 | P2 `internal/adapter`、`internal/funnel`、`internal/campaign`、`internal/scheduler`、`internal/gateway`、`internal/datarsi` | 2 |
| M3 | P3 `internal/search`、`internal/tools`、`internal/mcp` 全链路闭环与 `CampaignService.Audit` | 3 |
| M4 | P4 `cmd/kernel-agent-rsi`、`examples/maca_adapter`、`C13–C15` 门禁、独立审查与归档推送 | 1–4 |

## 待决定

- 无（按默认值执行）。
