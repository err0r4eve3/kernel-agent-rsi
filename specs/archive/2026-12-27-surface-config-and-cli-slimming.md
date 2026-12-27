# 配置、MCP 工具面与 CLI 表面彻底瘦身

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

`2026-12-25` 砍掉内置慢模型 `Optimize` 循环后，遗留的 `internal/brief`、`OptimizeConfig` 死字段与硬覆盖 JSON 标签、战役默认屏蔽的 20+ 个 MCP 工具以及 `cmd/kernel-agent-rsi` 的 25 个顶层命令与数百个 Flag 未同步收敛，既误导配置又白占代理上下文；后续新机制也常设为默认关闭开关，主路径根本调用不到。

## 目标

1. 在 `L0/L1` 下线 `internal/brief`、`codeslice.Graph.Slice` 与 `patch.ApplyToFile`，并将 `memory.ExportRLVR` 默认奖励日程切换为 `milestone`（默认步长折扣 `0.95`）。
2. 在 `L3 internal/search` 删除 `OptimizeConfig.Budget` 与 `SlowLLMTelemetry.PortfolioSpeedup` 死字段，将硬覆盖或仅内部使用的字段改为 `json:"-"`（公开 JSON 字段降至 `<= 36` 个），同步清理示例 JSON 残留。
3. 在 `L3 internal/mcp` 下线 16 个非聚焦冗余 MCP 工具（总工具数从 36 降至 20），并将 `kb_search` 参数从 13 个收敛至 5 个（其余由 `ActiveKBScope` 自动注入）。
4. 在 `L4 cmd/kernel-agent-rsi` 下线 `brief`、`patch`、`board` 顶层命令，归并 `rsi`、`memory`、`bench`、`screen`、`autotune`、`campaign` 子命令与冗余 Flag（`cmd/` Flag 定义总数 `<= 320`），同步更新 `README*.md` 并通过全量门禁。

## 非目标

- 不修改 `internal/store` SQLite Schema（`SchemaVersion` 不变，保持 `C8` 表读写闭环）。
- 不修改 Rust `crates/karsi-core` 的 IPC 操作码（保持 `C17a/C17b` Go↔Rust 双向一致）。
- 不改变聚焦战役 7 步核心协议（`campaign_start|next|submit|sweep|result|finish|friction`）及已封存账本兼容性。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角依赖：工具面归属 `internal/tools` 与 `internal/mcp`，存储归属 `internal/store`，探针归属 `internal/probe`，调度归属 `internal/scheduler`，子进程隔离归属 `internal/proc`，LLM 出站归属 `internal/gateway`；保持 `CGO_ENABLED=0` 与零 Python 控制面（允许纯 Go `modernc.org/sqlite`）。
- 必须保持 `A1–A8` 与 `C1–C18`（含 `C8` SQLite 读写闭环、`C9` `go/types` 全程序可达与零死符号、`C10` 聚焦 MCP hint 可达、`C12` `CampaignService` 主入口闭包、`C16` MCP builtin 委托与 handler↔schema 对齐、`C17` Go↔Rust IPC 对齐）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 采用方案 3 全层瘦身 | 一次清掉不可达的旧循环残留与冗余参数表面 | 只改示例 JSON：无法阻止死字段与冷门开关继续扩散 |
| 保留 `EnableDropout` 字段仅改 `json:"-"` | 同时满足 `C6` 消费检查与隐藏硬覆盖配置 | 直接删字段：破坏 `campaignRunConfig` 默认 prune 行为 |
| `ExportRLVR` 默认 `milestone` + `0.95` 折扣 | 让防作弊奖励在主路径自动生效，减少手传参数 | 保持默认 `linear`：常规调用仍拿不到新奖励机制 |
| 合并 `bench roofline`/`router` 保留所有 `verify` 调用 | 削减 CLI 子命令同时保持 `C17a` IPC 双向一致 | 删除 `SelectRouter`/`ByteFloor` 命令：会触发 `C9`/`C17a` 失败 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0/L1` 包与默认策略清理 | P2 `L3` `OptimizeConfig` 与示例瘦身 | P3 `L3` MCP 工具面与 Schema 瘦身 | P4 `L4` CLI 归并瘦身与文档验收 |
|---|---|---|---|---|
| 1 L0/L1 下线与默认 RLVR | X | | | |
| 2 OptimizeConfig 公开面收敛 | X | X | | |
| 3 MCP 工具与 kb_search 瘦身 | X | X | X | |
| 4 CLI 归并、文档与全门禁 | X | X | X | X |

## 验收标准

1. 当运行 `go test ./internal/codeslice/... ./internal/patch/... ./internal/memory/...` 时，`internal/brief` 已移除，且零配置 `ExportRLVR` 默认输出 `milestone` 折扣奖励而显式 `linear` 保持线性分值。验证：`CGO_ENABLED=0 go test ./internal/codeslice/... ./internal/patch/... ./internal/memory/...`。
2. 当检查 `OptimizeConfig` 公开 JSON 字段并运行 `internal/search` 测试时，公开 JSON 字段数 `<= 36`，硬覆盖字段均为 `json:"-"`，且 `TestOptimizeConfigFieldsConsumedInSearch` 通过。验证：`CGO_ENABLED=0 go test ./internal/search/...`。
3. 当查询 MCP `tools/list` 时，总工具数 `<= 22`、`kb_search` 参数仅含 5 个属性，且 `C10`/`C16` 门禁通过。验证：`CGO_ENABLED=0 go test ./internal/mcp/...`。
4. 当运行 `make build && make test && make test-race && make check` 时，`cmd/` Flag 总数 `<= 320`、`usage()` 与实现一致，全部单测、竞态测试与 `A1–A8`/`C1–C18` 门禁通过。验证：`make build && make test && make test-race && make check`。

## 待决定

- 已定：采用方案 3（配置、MCP 工具面、CLI 子命令与 Flag 一并归并瘦身）。
