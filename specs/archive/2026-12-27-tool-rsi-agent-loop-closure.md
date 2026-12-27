# 工具接入 RSI 与 Agent 流程全闭环修复

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

审计（`HEAD 5348676`）检出 5 处半闭环与 2 处孤岛工具：无固定战役绑定的 MCP 漏读动态 `CampaignScope` 且多活跃战役下 `ObserveContextReadWithResult` 会广播污染所有战役目录；CLI 降级路径绕过归因、`LoadRatchetFilter` 与演进 `verifier_rules.json`；聚焦 MCP 缺少 4 个诊断工具留痕且关闭 `hw_record`；`experience_entries` 只注入不结算；`recordCloseReviews` 绕过 `campaign.ReviewClaim`；`ParseSanitizer` 与 `campaign_sweep`（静态剪枝/Eagle）未接通。

## 目标

1. 在 `L0/L1` 为 `AssembleActiveContext` 透传并过滤 `experience_entries` ID，将 `ParseSanitizer` 接入 `funnel` T1 自动诊断，并让 `ReviewClaim` 支持样本中位数与 `total_time` 对账。
2. 在 `L3 internal/search` 闭环 `experience_entries` 会话归因与 Ratchet 结算、杜绝多活跃战役广播串台、升级 `campaign_sweep` 自动硬件可行性剪枝与 Eagle 搜索，并在收尾真实调用 `campaign.ReviewClaim`。
3. 在 `L3 internal/mcp` 为知识/记忆/硬件/诊断工具补齐动态 `CampaignScope`、将 `hw_record` 纳入聚焦工具集，并扩展 `serveTool` 正向留痕覆盖。
4. 在 `L4 cmd/kernel-agent-rsi` 通过零新增 Flag 的活跃战役桥接让 CLI 降级命令同步接入作用域、Ratchet、演进规则与归因留痕，并补齐跨进程与单测验证。

## 非目标

- 不修改 SQLite Schema（保持 Schema 14 不变）。
- 不新增 CLI Flag（守卫 `cmd/` Flag 总数 `<= 320`），不新增 MCP 工具总数（保持 `<= 22`）。
- 不重构独立的 `queue`、`explain`、`replay` 或 `bench` 运维命令。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：持久化与经验检索归 `internal/store`，工具注册归 `internal/tools`，锁与原子写归 `internal/proc`，硬件架构识别归 `internal/verify`，记忆库与单位换算归 `internal/memory`，资源调度归 `internal/scheduler`（本次不改）。
- 保持 `CGO_ENABLED=0`、`A1–A9` 与 `C1–C18`（含 `C16b` Schema↔Handler 对齐），且文档/技能命令与子进程参数字符串反扫零漂移。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `experience_entries` 用 `exp:` 前缀入 Ratchet 池 | 复用既有淘汰机制并避免与 KB 卡 ID 冲突 | 新建 SQLite 淘汰表：违反不改 Schema 14 约定 |
| 多战役未传 `campaign` 时放弃归因广播 | 彻底阻断 `diag_ir_events.jsonl` 与 refs 串台 | 广播给所有活跃战役：会污染无关战役审计与结算 |
| `ReviewClaim` 新增 `UseMedian` 与 `ObjectiveMode` 可选字段 | 对齐 Rust `verdict.rs` 原始样本中位数且兼容旧单测 | 强改默认值：破坏既有 `TestCriticalReviewClaimAndStop` 语义 |
| CLI 经 `KARSI_CAMPAIGN` 与唯一活跃战役零 Flag 桥接 | 守住 320 Flag 上限同时闭环无 MCP 降级路径 | 为每个子命令加 `--campaign`：超出 Flag 数量门禁 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0/L1` 召回/诊断/验算 | P2 `L3` Search 结算与 Claim | P3 `L3` MCP 动态作用域 | P4 `L4` CLI 桥接与验证 |
|---|---|---|---|---|
| 1 召回 ID、Sanitizer 与中位数验算 | X | | | |
| 2 经验结算、Eagle Sweep 与 ReviewClaim | X | X | | |
| 3 MCP 作用域、`hw_record` 与留痕 | X | X | X | |
| 4 CLI 降级闭环与端到端验收 | X | X | X | X |

## 验收标准

1. 当 T1 Sanitizer 失败或 `AssembleActiveContext` 命中经验时，系统填充 `ScreenReport.SanitizerReport` 与 `ExperienceIDs` 并过滤已驱逐条目；`ReviewClaim(UseMedian=true)` 按原始样本中位数判定。验证：`CGO_ENABLED=0 go test ./internal/store ./internal/funnel ./internal/campaign`。
2. 当 `experience_entries` 经 `RecallForMode` 注入并随负向提交结算后，系统写入 `ratchet_pool.json` 并在驱逐后屏蔽再次召回；`campaign_sweep` 剪枝 `num_warps`/共享内存超限组合且大空间启用 Eagle；收尾 `CONFIRMED` 经 `ReviewClaim` 写 `reviews`。验证：`CGO_ENABLED=0 go test ./internal/search`。
3. 当未绑定固定战役的真实 MCP 进程在双战役下运行 `recall`/`kb_get`/`kb_search`/`hw_record`/`diag_ir` 时，传 `campaign` 精确读写目标战役，不传则拒绝且绝不污染另一战役的 `diag_ir_events.jsonl` 与 `active_context_refs.json`。验证：`CGO_ENABLED=0 go test ./cmd/kernel-agent-rsi -run 'AgentTools'`。
4. 当真实 CLI 子进程在唯一活跃战役下运行 `kb search`、`lint kernel`、`diag ir` 时，自动屏蔽淘汰卡、命中 `verifier_rules.json` 并写入归因与 `diag_ir_events.jsonl`；文档/技能命令字符串反扫与全门禁零失败。验证：`make build && make test && make test-race && make check`。

## 待决定

- 已定：用户确认直接修复，全部按推荐默认值执行。
