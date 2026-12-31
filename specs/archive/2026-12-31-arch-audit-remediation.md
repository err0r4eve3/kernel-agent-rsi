# 架构审查缺陷与退步完整修复

状态：已交付　日期：2026-12-31　时间预算：1 个会话

## 问题

`scratch/2026-12-31-arch-audit/REPORT.md` 审查 `d6689b1` 与 `0538901` 后指出 11 项代码缺陷与 1 项规格归因偏差：合入引入三处退步（`inspectOnce` 预检失败阻断 `campaign_start`、`runner` 60 秒截断大目录远程传输且 `tar|ssh` 无保活、`autotune` 二次运行记忆 ID 冲突且缺探针/收据），同时仍存带外 `runProfile`/`campaign_autonomy`/`doctor` 缺 `LockTimeout`、`profile` 战役外锁死 0 号卡、锁目录损坏漏包 `ErrInfra` 误计入候选、`recall` 与棘轮/规则读取遇错放开过滤、占位预检记为 `pass` 且战役内 `screen`/`profile` 未挂真实探针、T1 常驻回退混用计时口径，以及 CLI 未走 `internal/tools` 注册表分派 12 个共享工具。

## 目标

1. 在 `internal/proc`、`internal/scheduler`、`internal/probe`、`internal/store`、`internal/adapter`、`internal/runner` 与 `internal/queue` 修复全部调度与远端退步：导出 `ErrLockDir` 哨兵并统一锁/预检故障分类，`inspectOnce` 预检失败安全退让，补齐带外剖析/`campaign_autonomy`/`doctor` 等锁时限，`profile` 支持 `--device` 与等锁提示，收口真实战役探针并将仅占位预检记为 `none`（含审计告警与 GC 保留），`autotune` 赋予单次运行唯一记忆前缀与探针收据，`runner` 文件传输改用连接保活与空闲断流且 `queue` 直调 `internal/probe`。
2. 在 `internal/funnel`、`internal/kb`、`internal/rsi`、`internal/tools` 与 `internal/verify` 收敛计时口径与闭锁过滤：T1 缓存键绑定实际传输路由并在常驻回退后重测对照，`autotune` 与历史 `scr-*`/`autotune-*` 增益统一按未确认暂定处理，`recall`、棘轮文件与无战役规则读取遇错一律报错，补齐守卫过滤与全算子/上限对拍测试。
3. 将 `cmd/kernel-agent-rsi` 全部 12 个共享工具统一改为构造 JSON 调用 `internal/tools` 的 `NewBuiltinRegistry` 与 `Registry.Dispatch`，消除双份处理器分叉并清理纯透传函数。
4. 升级 `scripts/` 门禁（`A9` 封禁未授权 `LockDevice`、`C16` 校验 CLI 走 `internal/tools` 分派、`D3` 覆盖函数初始化输入结构体与 `*ID` 字符串字段），在 `docs/defect-classes.json` 登记 `2026-12-31-arch-audit` 全部 11 项发现，更正归档规格与 `docs/decisions.md` 归因并完成真机回退验证。

## 非目标

- 不拆分 `internal/search` 主体文件，不修改 `internal/store` 的 SQLite 表结构（`SchemaVersion` 保持 17），不新增 MCP 工具名。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范包边界（`CGO_ENABLED=0`），保持 22 个 MCP 工具（专注模式 21 个、托管 `--no-finish` 19 个）契约兼容。
- 全部新增检查须先在未修代码形态上验证失败且不硬编码具体缺陷函数名或字段名，保持 `leak-check` 零命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `runner` 控制命令保 60 秒时限，文件传输走 SSH 保活与管道空闲监控 | 既防远端失联卡死 `queue.lock`，又不截断 >600 MB 大输入传输 | 传输统一设固定墙钟上限：大算子输入目录会被超时误杀 |
| 仅占位探针记 `preflight_status="none"` 且 `NewCampaignJobScheduler` 注入真实战役探针 | 区分“已跑主机/GPU 探针”与“未配置探针”并消除战役内工具旁路 | 占位探针继续记 `pass`：审计无法识别无探针裸跑 |
| CLI 12 个共享工具统一经 `internal/tools` `Registry.Dispatch` 执行 | 彻底消灭 CLI/MCP 默认值、过滤、回退与归因双写漂移 | 维持两份处理器靠单点测试补洞：新增工具或字段仍会分叉 |

## 设计矩阵

| 目标 \ 设计参数 | P1 调度预检与远端收敛 | P2 计时口径与闭锁过滤 | P3 CLI 注册表统一分派 | P4 门禁台账与文档闭环 |
|---|---|---|---|---|
| 1 调度与远端退步修复 | X | | | |
| 2 计时口径与闭锁过滤 | X | X | | |
| 3 CLI/MCP 12 工具合一 | X | X | X | |
| 4 机械门禁与台账闭环 | X | X | X | X |

## 验收标准

1. 当 GPU 繁忙、预检失败、锁目录损坏、远端 `ssh` 挂起或连续两次运行 `autotune` 时，系统在 `inspectOnce`/带外 `campaign_submit(profile=true)`/`doctor` 按时退让返回，损坏锁目录归为 `ErrInfra`+`ErrSetup`，`profile --device` 锁定目标卡，写入 `preflight_status="none"` 与毫秒锁等待收据后按真实查询条件读回命中且单位一致并触发审计提示，远端挂起限时返回且大传输不被 60 秒截断，两次 `autotune` 记忆写入后均可按查询读回。验证：`go test -race ./internal/proc/... ./internal/scheduler/... ./internal/runner/... ./internal/queue/... ./internal/profiler/... ./internal/search/...`。
2. 当常驻进程在 T1 候选上崩溃回退、战役内运行 `screen`/`autotune` 获得 `GAIN` 或 `ActiveKBScope`/棘轮/规则读取失败时，系统隔离常驻与子进程 T1 缓存键并重测对照，未复测增益标为 `provisional-unconfirmed`，范围读取失败闭锁报错，守卫过滤与 Go↔Rust 求解器上限对拍全部通过。验证：`go test -race ./internal/funnel/... ./internal/kb/... ./internal/rsi/... ./internal/verify/... ./internal/tools/...`。
3. 当分别经真实 CLI 子进程与 MCP 调用全部 12 个共享工具时，系统经 `internal/tools` `Registry.Dispatch` 返回一致结果与归因记录。验证：`go test -race ./cmd/kernel-agent-rsi -run 'TestCLIAndMCPReturnSameResult|Toolchain|AgentTools|CLI'`。
4. 当运行全套架构门禁、缺陷台账自检、竞态测试与 `leak-check` 时，系统全部通过且 `2026-12-31-arch-audit` 11 项发现完整入账（`complete: true`）。验证：`./scripts/arch_lint.sh --selftest && go run ./scripts --class-selftest && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 调度锁时限、预检退让、`preflight_status="none"`、`ErrLockDir` 分类、`profile --device`、`autotune` ID/收据与 `runner`/`queue` 修复 | 1 |
| M2 | P2 T1 回退计时口径隔离、暂定增益门控、`recall`/棘轮/规则闭锁与守卫测试扩展 | 2 |
| M3 | P3 CLI 12 个共享工具接入 `internal/tools` `Registry.Dispatch`、透传函数清理与表驱动对齐测试 | 3 |
| M4 | P4 `A9`/`C16`/`D3` 门禁升级、`docs/defect-classes.json` 登记、文档归因修正、真机验证与归档推送 | 4 |

## 待决定

- 无
