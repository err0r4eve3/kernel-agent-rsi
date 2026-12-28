# 战役记忆飞轮二期：分层路由、隔离召回与引用棘轮闭环

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

当前 `internal/memory` 的 `RecallForArch` 只过滤硬件画像，异构架构 L1 笔记和 L2 记录会跨架构泄漏，也缺少同题留出过滤；`index.md` 只有标题没有紧凑 hook 且未接入战役首屏；Dream 把未确认的战役中间 `GAIN` 混入 `Verified Gains`；`recall` 命中后不回写引用计数与棘轮淘汰名单。

## 目标

1. 在 `internal/memory` 与 `internal/funnel` 为 L2 记录补齐任务、战役、确认态与物理资源元数据，溢出自动补检索词，并提供追加式防注入便签 `ad_hoc/`。
2. 在 `internal/memory` 实现三层架构隔离、同题留出、基于效用统计的渐进行读取 `ReadItem` 与带单行 hook 的紧凑 L0 路由。
3. 在 `internal/rsi` 为 Dream 增加最小信号门、认识论分层（未确认增益降级为观察）、物理句柄保真、`ad_hoc` 收编与水位防抖锁。
4. 在 `internal/search` 与 `internal/mcp` 接通首屏 `memory_routes` 注入、扩展 `recall` 按行读取与隔离校验，以及 `note:<slug>` / `ep:<id>` 引用回流与棘轮淘汰结算。
5. 在 `cmd/kernel-agent-rsi` 对齐 `memory ad-hoc` 与 `memory recall` 跨进程作用域，登记规则执行者并完成端到端回归验证。

## 非目标

- 不引入向量数据库或嵌入模型，保持纯 Go BM25 检索与文件真源。
- 不修改 `internal/store` 的 SQLite Schema（`SchemaVersion` 不变）。
- 不新增顶层 MCP 工具名（保持 `<= 22` 个工具），不修改 `dist/aka-rsi-share-kit`。
- 不在主会话放开直写 `notes/`（`note-writer=dream` 下仍只允许追加 `ad_hoc/` 便签）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 分层：原子写与文件锁统一经由 `internal/proc`（`LockFile` / `TryLockFile` / `WriteFileAtomic`），架构识别统一复用 `internal/verify`（`SameArch` / `CanonicalArchTag`），工具契约对齐 `internal/tools`，不动 `internal/scheduler` 调度。
- 不修改 `internal/store` 的 SQLite Schema（`SchemaVersion` 不变），不新增顶层 MCP 工具名，保持原有 `recall` 返回的 `{"hits": [...]}` 兼容；核对 `README.md`、`README.zh-CN.md`、`skills/kernel-agent-rsi/SKILL.md` 及调用方命令字符串一致，且 `SKILL.md` `<= 6144` 字节。
- `internal/memory` 中新增持久化状态文件 `cache/usage_stats.json` 与 `cache/dream_watermarks.json` 须具备明确读写闭环（通过 C13 与 A9 检查），核心 RSI 路径禁止丢弃错误（C15）。
- `internal/mcp` 的 `recall` 结构体解码字段与 `inputSchema.properties` 严格一一对应（C16），CLI flag 总数 `<= 320` 且全部写入 `usage()`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 前台追加 `ad_hoc/` 便签，后台 Dream 整合 | 并发安全、可先脱敏并拦截安全降级指令，且保留来源标签 `[ad-hoc note]` | 放开主会话直写 `notes/`：破坏 `note-writer=dream` 门禁且易格式腐化 |
| 以独立子命令 `memory ad-hoc` 承载便签写入 | 零新增 CLI flag（严守 `320` 硬上限）且与 `note` 语义隔离 | 给 `memory note` 加 `--ad-hoc` flag：触碰 321/320 门禁上限 |
| 复用 `recall` 增加 `id` / `line_offset` / `max_lines` | 保持 MCP 工具面紧致（`<= 22`）并复用同一套 `isItemAllowed` 隔离校验 | 新增独立 `memory_read` 工具：增加工具选择成本并触碰数量上限 |
| 效用统计落盘 `cache/usage_stats.json` 并接入既有 `ratchet_evicted.json` | 零 Schema 变更，高净贡献笔记优先驻留 L0 与 Dream 24 KB 预算，有害笔记自动淘汰 | 新增 SQLite 表：违反不变更 `internal/store` Schema 的约束 |
| 战役中间 `GAIN` 标 `confirmed=false`，仅 `confirm` 后写 `confirmed=true` | 阻断未经新种子复测的偶发加速污染长期 `Verified Gains` | 所有 `GAIN` 直接进 `Verified Gains`：重演过拟合与虚高记忆污染 |

## 设计矩阵

| 目标 \ 设计参数 | P1 元数据与便签 | P2 隔离与 L0 路由 | P3 Dream 分层防抖 | P4 战役与 MCP 闭环 | P5 CLI 与门禁 |
|---|---|---|---|---|---|
| 1 L2 溯源与便签 | X | | | | |
| 2 隔离、渐进读与 L0 | X | X | | | |
| 3 Dream 分层与防抖 | X | X | X | | |
| 4 首屏路由与棘轮结算 | X | X | X | X | |
| 5 CLI 对齐与回归验证 | | X | | X | X |

## 验收标准

1. 当 `internal/funnel` 记录含溢出或任务名的 L2 记录或调用 `AppendAdHocNote` 时，系统脱敏并拦截 `ML02` 安全降级内容，在 `note-writer=dream` 下写入配对 `note_import` 记录，且用 `register spill n_spills` 可查到并命中溢出记录。验证：`go test ./internal/memory ./internal/funnel`。
2. 当按 `Arch` 与 `HoldoutTask` 调用 `RecallWithOptions`、`RoutesForScope` 或 `ReadItem` 时，系统过滤异构架构、同题派生项与淘汰项且读回一致，直接猜 `id` 读取也被拒绝。验证：`go test ./internal/memory -run TestRecall|TestReadItem|TestRoutes`。
3. 当执行 `Dream` 时，系统将 `confirmed=false` 的战役中间 `GAIN` 归入 `## Observations` 并标 `(provisional-unconfirmed)`，收编 `ad_hoc` 便签附 `[ad-hoc note]` 且保留原文件；无新增有效记录时 `ShouldAutoDream` 返回跳过。验证：`go test ./internal/rsi`。
4. 当真实 MCP 子进程服务战役并调用 `recall`（搜索或按 `id` 分行读）后提交结算时，首屏 `memory_routes` 命中且记录 `note_idx:<slug>`，召回命中写入 `active_context_refs.json` 并递增 `usage_stats.json`，结算回写 `helpful_count`/`harmful_count` 与 `ratchet_pool.json`，淘汰后下一轮 `recall` 与路由不再命中。验证：`go test ./internal/search ./internal/mcp ./cmd/kernel-agent-rsi -run TestMemoryFlywheelArchHoldoutAndCitationRatchet`。
5. 当真实 CLI 子进程执行 `memory ad-hoc` 与 `memory recall` 时，跨进程作用域对齐且写入后能被按条件查到并读回一致，全仓门禁通过。验证：`go test ./cmd/kernel-agent-rsi -run 'AgentTools|DocumentedCommands|TestMemoryFlywheelArchHoldoutAndCitationRatchet' && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1+P2：`internal/memory` 与 `internal/funnel` 元数据、便签、隔离召回、渐进读与 L0 路由 | 1,2 |
| M2 | P3：`internal/rsi` Dream 认识论分层、便签收编与水位防抖 | 3 |
| M3 | P4+P5：`internal/search`、`internal/mcp`、`cmd/kernel-agent-rsi` 闭环接通、回归测试与门禁 | 4,5 |

## 待决定

- 无（用户已授权按方向补全并自主完成 spec 与落地，全部按默认值执行）。
