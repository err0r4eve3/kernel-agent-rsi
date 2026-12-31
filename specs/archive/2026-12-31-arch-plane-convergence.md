# 架构分层与调度控制面统一收敛

状态：已交付　日期：2026-12-31　时间预算：1 个会话

> 更正（2026-12-31，`scratch/2026-12-31-arch-audit/REPORT.md`）：下文把 `inspectOnce`/`runProfile` 计量失效归因于包的层级，这一归因有误。两者在 L3，原本就能调用 L2 的 `scheduler`；根因是时限和计量放在了已经持锁的回调里。`screen` 原本持有同一把锁，缺的是预检、时限、计量和收据。重复实现的工具是 12 个。后续修复见 `specs/2026-12-31-arch-audit-remediation.md`。

## 问题

`docs/arch-contract.json` 将仅依赖 L0 的 `internal/scheduler` 放在 L2、将 `internal/tools` 放在 L1，导致 L1 的 `funnel`/`profiler`/`queue` 无法直接接入统一调度器（引发 `inspectOnce`/`runProfile` 锁等待计量与超时退让失效、`karsi profile`/`screen` 绕过调度锁），22 个工具中有 14 个在 `internal/mcp` 与 `cmd/` 重复实现且行为分叉，`cmd/` 混入 2,326 行活体会话与并发调度逻辑，`adapter`/`funnel` 三路传输与 Python 公共层存在重复代码。

## 目标

1. 在 `docs/arch-contract.json`（`L0→L4`）将 `internal/scheduler` 下沉至 L1，内置 `LockTimeout` 与 `internal/proc` 锁等待追踪，统一收口 `funnel`、`profiler`、`queue`、`autotune`、`inspectOnce` 的 GPU/Profile 槽位锁与 `internal/probe` 预检及 `internal/store` 的 `scheduler_jobs`/`probe_events` 落库，删除 `screen_scheduler.go`、`SubmitCompileAsync`、`adapter.HeldEnv` 与内层重复 `funnel.lockDevice`，并将 `runner` 的同步 `scp` 收归 `internal/proc.RunIsolated`、为后台脱离 `ssh` 加统一超时上界。
2. 在 `internal/adapter` 抽出统一 `Transport` 接口收敛 `single`/`multi`/`resident` 三路调用以消除 `internal/funnel` 重复分支，将算子文件发现从 L0 `internal/verify` 迁至 L1 `internal/harness`（保持 `internal/memory` 换算原语在 L0），并清除 `examples/_shared` 重复函数定义。
3. 将 `internal/tools` 上提至 L2，收口全部 22 个工具处理器、`CampaignScope.ApplyToScreenConfig`、统一候选产物解析与读写归因钩子，由 `internal/mcp` 与 `cmd/kernel-agent-rsi` 共用，修复 `kb_get` 与 `profile_analyze` 的 CLI/MCP 行为分叉。
4. 将 L4 `cmd/` 中 2,326 行活体代理会话、多 Worker 分片、Multi-Start 与 `internal/gateway` 切模编排抽离为 L3 `internal/session`，并将 `internal/search` 中静态桶路由代码合成抽离为 L1 `internal/synth`。
5. 升级 `scripts/arch_lint.sh` 与 `scripts/ast_boundary_check.go` 门禁及自测，机械拦截 `internal/mcp` 私写业务处理器与绕过 `internal/scheduler` 的设备加锁。

## 非目标

- 不新增或删除 CLI 子命令、Flag 及对外 22 个 MCP 工具名称；不拆分 `internal/store` 的 SQLite 单库文件。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖，允许纯 Go `modernc.org/sqlite`（`CGO_ENABLED=0`），不修改 `internal/store` 的 SQLite Schema（`SchemaVersion` 不变）。
- 保留 22 个 MCP 工具（专注模式 21 个、托管 `--no-finish` 19 个）的 JSON 参数兼容，完成子进程参数与文档/技能命令字符串反扫。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `internal/scheduler` 下沉 L1、`internal/tools` 上提 L2 | 消除 L1→L2 回调反转并让 `internal/tools` 合法聚合 L1 `funnel`/`profiler`/`scheduler` | 保留原层级继续传闭包：无法消除双写工具与重复加锁缺陷 |
| 2026-12-31 `runner` 仅同步 `scp` 走 `RunIsolated`、后台 `ssh nohup` 保有界 `CommandContext` | `RunIsolated` 退出时杀整个 PGID 会误杀本地 mock-`ssh` 派生出的脱离后台子进程 | `ssh nohup` 硬走 `RunIsolated`：实测杀死后台守护进程导致队列作业中断 |
| 抽离 L3 `internal/session` 与 L1 `internal/synth` | 让 `cmd/` 退回纯 CLI 解析壳层并为 `internal/search` 剥离独立平面 | 全留 `cmd/` 与 `search`：无法在进程内复用会话运行时且包耦合持续恶化 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L1 调度底座 | P2 统一传输与去重 | P3 L2 统一工具层 | P4 L3 会话与 L1 合成包 | P5 机械门禁固化 |
|---|---|---|---|---|---|
| 1 调度底座与锁统一 | X | | | | |
| 2 传输收敛与验证去重 | X | X | | | |
| 3 22 工具单一来源 | X | X | X | | |
| 4 会话与合成平面解耦 | X | | X | X | |
| 5 机械门禁固化 | X | X | X | X | X |

## 验收标准

1. 当 GPU 槽位被占用时，系统在 `inspectOnce` 超时后立即退让且在 `runProfile`/`screen`/`profile` 真实写入并读回非零锁等待跨度与 `scheduler_jobs` 收据。验证：`go test -race ./internal/scheduler/... ./internal/funnel/... ./internal/profiler/... ./internal/search/...`。
2. 当通过 `adapter.Transport` 运行单测与 Python 适配器套件时，系统在 resident/multi/single 三种路径给出一致结果且单定义检查零重复。验证：`make test-py && go test -race ./internal/adapter/... ./internal/funnel/... ./internal/verify/...`。
3. 当真实 CLI 与真实 `mcp` 子进程端到端调用 `kb get opt-*`、`profile --backend auto` 及全部 19/22 个工具时，系统经 `internal/tools` 返回一致结果且文档与技能字符串反扫零断链。验证：`go test ./internal/tools/... ./internal/mcp/... ./cmd/kernel-agent-rsi -run 'Toolchain|AgentTools|DocumentedCommands|CLI'`。
4. 当运行 `karsi campaign run`、分片 Worker、Hook 与路由合成时，系统通过 `internal/session` 与 `internal/synth` 完成闭环且 `dsm.py` 零逆向边。验证：`go test -race ./internal/synth/... ./internal/session/... ./cmd/kernel-agent-rsi/... && python3 -I ~/.agents/skills/lens/scripts/dsm.py --arch-contract docs/arch-contract.json --repo .`。
5. 当执行全套构建、竞态测试与真实边界门禁及自测时，系统全部通过且 `leak-check` 零命中。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 `internal/scheduler` 下沉 L1、锁等待/超时修复与 `runner`/`queue`/`funnel`/`profiler` 调度收口 | 1 |
| M2 | P2 `adapter.Transport` 统一传输、`verify` L0 净化与 Python 重复清理 | 2 |
| M3 | P3 `internal/tools` 上提 L2，收口全部 22 个工具、产物解析与 `ScreenConfig` 装配 | 3 |
| M4 | P4 抽离 L3 `internal/session` 与 L1 `internal/synth`，P5 门禁升级与全量验收归档 | 4,5 |

## 待决定

- 无
