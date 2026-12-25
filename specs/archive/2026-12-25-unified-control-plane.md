# 统一控制面与砍除冻结包架构收口

状态：已交付　日期：2026-12-25　时间预算：2 个会话（估计 3–4 小时）

## 问题

控制面分裂为 4 个重复静态链接的 Go 二进制（合计 68 MB），存在同名命令打架（两套 `campaign`、两套 `rsi`/`rollback`、新旧 `top`/`watch`）与 4 个散落隐藏目录；`internal/scheduler` 仅持进程内 `chan` 锁；已停做的冻结代码（`internal/orchestrate`、`internal/relay` 与 `internal/search` 内置 8k 行慢模型 `optimize` 循环）仍混装在控制面中拖累构建与配置。

## 目标

1. 将运行时状态统一收拢至单一根目录 `.karsi/`（`KARSI_ROOT`），将跨进程设备文件锁收口至 `internal/scheduler`（联动 `internal/probe` 预检与 `internal/store` `scheduler_jobs` 收据），打通 `experience_entries` 检索并删除孤岛 `tasks`/旧轮次 `protocols`/`rounds` 状态机（升 Schema 11）。
2. 直接砍掉冻结的 `internal/orchestrate`、`internal/relay` 及 `internal/search` 内置慢模型 `optimize` 循环（含 `Proposer`/`Planner`/`mode_*`），将 `CampaignService` 收敛为纯确定性战役与评测引擎并使用零 `argv` 伪造的类型化配置。
3. 统一文件记忆与 SQLite Data/Harness 飞轮的 RSI 生命周期控制面（合并两套 `rsi` 与 `rollback --kind memory|rules|harness`），下沉纯文本脱敏原语至 `internal/store`，并修复 `package_release.sh` 对 `kb/curated/*.json` 的清单计数与校验。
4. 删除 `cmd/karsi-ctl`、`cmd/karsi-rsi`、`cmd/karsi-relay` 及废弃的 `optimize`/`watch`/`task`/旧 `campaign` 入口，将全部现役能力直接收编进单一 Go 控制面二进制 `kernel-agent-rsi`（总 Go 二进制体积 ≤ 25 MB）。

## 非目标

- 改动 Rust `crates/karsi-core`（`karsi-verify`）数值验证算法或破坏已封存旧 Schema 5–10 `campaigns.db` 账本的 `OpenReadOnly` 只读审计。
- 改变外部编码代理使用的 MCP `tools/list` 现役战役 7 大操作协议（`internal/tools`）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：子进程隔离走 `internal/proc`，SQLite 持久化走 `internal/store`，硬件与环境探测走 `internal/probe`，工具定义走 `internal/tools`，唯一出站 LLM HTTP（供离线 `rsi distill` 与安全网关使用）走 `internal/gateway`，GPU/Profile/LLM 准入与跨进程槽位锁走 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译与零 Python 控制面；全仓满足 `A1–A8` 与 `C1–C11`（SQLite 表读写闭环、零孤儿导出、MCP `<hint>` 工具可达）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 直接删除冻结的 `orchestrate`、`relay` 与内置 `optimize` 慢模型循环 | 彻底清除 ~11k 行停做代码与伪造 `argv` 历史包袱，让控制面只服务外部强代理战役 | 继续冻结保留或拆子包维护：徒增编译体积、配置耦合与维护负担 |
| 直接合为单一 Go 二进制 `kernel-agent-rsi`，不留旧二进制或软链兼容壳 | 消除多入口心智负担并将 Go 构建产物从 68 MB 压降至 ~18 MB | 保留 4 个二进制或兼容壳：延续同名命令包袱与 3 倍体积膨胀 |
| 放弃 4 个散落点目录，直接统一到单一 `.karsi/` 运行时根 | 所有子命令天然共享 `.karsi/{campaigns.db,campaigns,memory,queue,rsi,locks}` | 多隐藏目录并存或回退探测：跨命令默认路径错位难以根治 |
| 跨进程 POSIX `flock` 槽位互斥收口至 `internal/scheduler` | 修复 `scheduler.Scheduler` 仅进程内 `chan` 互斥、跨 worker 进程失效的漏洞 | 依赖调用方手写锁调用：新评测路径易漏锁导致多进程抢卡 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` + `internal/probe` + `internal/scheduler` + `internal/gateway` 单一根、跨进程锁与死状态机清理 | P2 删除 `internal/orchestrate` + `internal/relay` + `internal/search` 内置 `optimize` 循环并净化配置 | P3 `internal/rsi` + `internal/datarsi` + `internal/harness` + `scripts/` 统一 RSI 面与打包 | P4 `cmd/kernel-agent-rsi` 单一主二进制收编与全仓门禁更新 |
|---|---|---|---|---|
| 1 `.karsi/` 单一根、跨进程调度锁与死状态机清理 | X | | | |
| 2 砍除全部冻结包与内置慢模型循环 | X | X | | |
| 3 统一 RSI 生命周期与 `kb/curated` 离线包校验 | X | | X | |
| 4 单一 Go 主二进制收编与全门禁通过 | X | X | X | X |

## 验收标准

1. 当两个独立进程并发经 `internal/scheduler` 请求同一 GPU 槽位或使用默认路径运行控制面时，后到进程阻塞等待 `.karsi/locks/` 跨进程文件锁，收据落库 `.karsi/campaigns.db` `scheduler_jobs`，且 `experience_entries` 可经战役经验检索召回。验证：`go test ./internal/scheduler/... ./internal/store/...`。
2. 当检查仓库目录与包依赖图并运行 `./scripts/arch_lint.sh` 时，`internal/orchestrate`、`internal/relay` 及 `RunOptimize` 已彻底移除，`CampaignService` 使用类型化配置直接初始化，全仓净移除逾 12,000 行停做生产代码且 `internal/search` 生产代码缩减 20% 以上。验证：`./scripts/arch_lint.sh && go test ./internal/search/...`。
3. 当执行 `kernel-agent-rsi rsi dream|ingest|curate|distill|flywheel|rollback --kind memory|rules|harness` 与 `./scripts/package_release.sh --verify` 时，三类回滚按类型生效、摩擦脱敏导出 `leak-check` 0 命中，且 `MANIFEST.json` 完整计入 `kb/curated/*.json`。验证：`go test ./internal/rsi/... ./internal/harness/... && ./scripts/package_release.sh --verify`。
4. 当执行 `make build`、`make test`、`make test-race` 与 `make check` 时，`bin/` 仅产出单一 Go 二进制 `kernel-agent-rsi`（≤ 25 MB，集成 `top`/`explain`/`gc`/`review`/`gateway`/`rsi`），全量门禁零失败零警告通过。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：`.karsi/` 统一运行时根、`internal/scheduler` 跨进程 `flock`、`experience_entries` 召回闭环与 Schema 11 移除 `protocols`/`rounds`/`tasks` | 1 |
| M2 | P2：删除 `internal/orchestrate`、`internal/relay` 与 `internal/search` 内置 `optimize` 慢模型循环，净化 `CampaignService` 类型化配置 | 2 |
| M3 | P3：统一 `rsi` 命令域与 `rollback --kind memory|rules|harness`，下沉脱敏原语，修 `package_release.sh` `kb/curated/*.json` 校验 | 3 |
| M4 | P4：删除 `cmd/karsi-{ctl,rsi,relay}` 并收编进 `cmd/kernel-agent-rsi`，更新 `docs/arch-contract.json`、门禁、文档并全量验收 | 1–4 |

## 待决定

- 已定：直接砍掉全部冻结代码（`orchestrate`、`relay`、内置 `optimize` 循环）；合为单一 Go 二进制 `kernel-agent-rsi`；移除遗留 `campaign`/`watch`/`task`；不背旧兼容包袱直接统一到 `.karsi/`。
