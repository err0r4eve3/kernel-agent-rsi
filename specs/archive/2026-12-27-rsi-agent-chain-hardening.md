# RSI 与 Agent 实验链路全量审查修复与永久门禁加固

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

对 `bbbe582`（含 `70aaa7e` KernelForge/C600 吸收）做 `L0→L4` 端到端审查后，确认存在多处真实断链与漏口：`internal/memory/coverage.go` 误读 `control_src` 且 `ClosedIndex` 未按 `arch`/基线隔离并截断 >12 常量；`internal/probe/agent_cli.go` 把无鉴权的 `settings.json`/`config.toml` 当作已登录；`verified-evidence` 正向 playbook bullet 绕过 `store.PromoteGain` 且否决时不撤回；`internal/runner/runner.go` 写 `job.pid` 失败会泄漏子进程且 `scp` 单引号破坏 OpenSSH 9+；`internal/funnel/replay.go` 与 `stage_verdict.go` 子集补测 Bonferroni 口径不一致；`internal/datarsi/retro_pipeline.go` 以只读连接调用 `DistillCampaign` 触发 DDL/写库且 `distill.go` 吞写错；`internal/search/native_router_synth.go` 漏填 `ExpectedGeomean` 致原生路由器全部被弃；`warm_start.go` 缺架构/workload/最新确认与禁用记忆门控；收尾报告、预算冻结、审计、并行 Worker 路由/审计游标与墙钟预算存在多处漂移。

## 目标

1. 收口 `L0`（`internal/memory`、`internal/probe`、`internal/store`）：统一 episode blob 常量并修复 `ClosedIndex` 跨架构/跨算子隔离与常量截断；收紧 CLI 鉴权探测；将 `verified-evidence` 纳入 `PromoteGain` 与撤回闭环。
2. 收口 `L1`（`internal/runner`、`internal/funnel`、`internal/datarsi`）：修复本地 PID 写失败泄漏与 SSH `scp` 路径引述；统一 `TopUpFWERComparisons` 与相对基线的 `HotPathAllocs` 检查；修复只读蒸馏与错误透传及 `round4` 负数舍入。
3. 收口 `L3`（`internal/search`、`internal/mcp`）：通过统一构造函数补齐原生路由器 `ExpectedGeomean`；收紧 `warm_start` 身份、冠军、禁用记忆与 GPU 预算门控；对齐收尾报告、`closed_at` 冻结预算与 `campaign audit`；对齐 `profile_analyze` schema。
4. 收口 `L4` 与永久门禁（`cmd/kernel-agent-rsi`、`scripts/arch_lint.sh`、`scripts/ast_boundary_check.go`、`scripts/real_boundary_audit.sh`）：隔离并行 Worker 的路由状态与审计游标，修复墙钟耗尽超时漏洞与跨 Harness 接力安全；对齐 CLI `memory recall`/`screen`/`rsi ingest`；升级 `A10`、`C15` 并新增 `C19`（blob 常量与路由器 `ExpectedGeomean`），配齐回归测试并登记执行者表。

## 非目标

- 不升级 SQLite Schema（保持 Schema 14 不变）。
- 不新增 CLI 子命令、不新增 CLI flag、不新增 MCP 工具。
- 不改动远端/Windows 宿主（`winHome` C 盘仅余 1.8 GB），所有修复与故障注入在本地完成。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 与 `L0→L4` 下三角分层及六大规范包归属（`internal/probe`、`internal/scheduler`、`internal/gateway`、`internal/tools`、`internal/store`、`internal/proc`）。
- 保持 `CGO_ENABLED=0`、`make test`、`make test-race`、`make check`（`A1–A10`、`C1–C19`、`go vet`、`leak-check` 0 命中、`demo`）全部通过。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `internal/memory/store.go` 导出 `Blob*` 常量并由 `C19a` 禁止裸字符串 | 结构上消灭 `control_src` vs `control.src` 类拼写漂移 | 仅改 `coverage.go` 单行：无法阻止后续再写错 |
| `verified-evidence` bullet 统一走 `store.PromoteGain` 并在 `A10` 封禁直写 | 让所有正向 playbook 条目均可按证据 ID 原子撤回 | 在 `revokeRejectedCampaign` 中只补删 SQL：仍允许未确认战役写入 |
| `newBucketRouterResult` 统一构造路由器结果并由 `C19b` 强制校验 `ExpectedGeomean` | 防止 Python/C/CUDA/HIP/MACA 任一后端再返回 0 增益 | 仅修 `native_router_synth.go`：同类后端仍可漏填 |
| `C15` 扩展至 `internal/datarsi` 与 `internal/harness` | 静态拦死 `_ = db.ApplyPlaybookDeltas(...)` 类静默吞错 | 仅靠人工 code review：易在新增文件中复发 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 记忆/探针/晋级原语 | P2 `L1` 执行/漏斗/蒸馏闭环 | P3 `L3` 战役热启/路由/收尾审计 | P4 `L4` 启动器/CLI对齐/永久门禁 |
|---|---|---|---|---|
| 1 `L0` 原语与隔离 | X | | | |
| 2 `L1` 执行、漏斗与蒸馏 | X | X | | |
| 3 `L3` 热启、路由与收尾 | X | X | X | |
| 4 `L4` 启动器与永久门禁 | X | X | X | X |

## 验收标准

1. 当 `ClosedIndex` 读取旧 `control.src`、>12 个常量或跨 `arch`/跨 `baseline_sha256` 的历史负例，或 `hasAgentAuthHint` 遇无凭据 `settings.json`/`config.toml`，或 `ApplyPlaybookDeltas` 试图直写 `verified-evidence` 时，系统分别正确恢复 `held_fixed` 与 `RE_OPENABLE`、阻断跨架构/跨算子误闭锁、返回 `false` 并拒绝直写。验证：`CGO_ENABLED=0 go test ./internal/memory ./internal/probe ./internal/store`。
2. 当本地 `runner.Start` 写 `job.pid` 失败、SSH `scp` 遇 OpenSSH 9+、`Replay` 回放子集补测多 shape 样本、`RunRetroPipeline` 以只读库调用 `DistillCampaign` 时，系统清理子进程组、不给 `scp` 远端路径加单引号、`Replay` 与实判 FWER 一致且只读蒸馏零 DDL/零写库。验证：`CGO_ENABLED=0 go test ./internal/runner ./internal/funnel ./internal/datarsi`。
3. 当 `campaign_sweep(mode="synthesize")` 运行在原生 `.c`/`.cu` 已评专家上、`Start` 检查热启动条件、已关闭战役执行 `report`/`Finish`/`Audit` 时，原生路由器填满 `ExpectedGeomean` 并晋级，热启动拒绝空/跨架构/错 workload/禁用记忆/低 GPU 预算，收尾 `report.json` 与 `Finish` 墙钟冻结一致且 `audit` 匹配最新 confirm。验证：`CGO_ENABLED=0 go test ./internal/search ./internal/mcp`。
4. 当 `campaign run` 并行多 Worker 切换模型、会话 1 出现 `malformed_tool_json` 后运行会话 2、墙钟 `rem<=0`、跨 Harness 遇私有 `ANTHROPIC_BASE_URL` 或非 OpenAI 模型名、CLI 处于禁用记忆模式时，路由/审计游标隔离、零误报摩擦、立即停轮、禁止错误跨端或传错模型名、不建 `./none/`，且 `A10`/`C15`/`C19` 在历史坏样例上全部拦截、全仓 0 误报。验证：`make build && make test && make test-race && make check`。

## 待决定

- 无（按用户指令与 `autonomous-delivery.md` 全程自主执行并验证）。
