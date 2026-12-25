# 吸收 C600 Prefill-Dense V5 魔改版 AKA 工程机制

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

`C600-Prefill-Dense-V5-Agent-NoWeights` 在 C600 真机场景中补齐了 5 项实用工程做法，而 `kernel-agent-rsi` 尚存对应缺口：`crates/karsi-core/src/diag.rs` 未完整解析 `MTregisters`/`STregisters`/`group_segment_fixed_size`/`Function properties for` 资源报告；`kb/curated/` 缺少裸 FP8 进 LDS 消费端反量化的 C600 负向卡；`internal/patch` 缺少带可选头部字段的 `SEARCH/REPLACE` 解析器；`internal/gateway` 未区分硬配额 429 与临时限流 429，且缺工具参数 JSON 崩坏时的免工具纯文本补交；`internal/search`/`internal/tools` 缺 `campaign_restore_parent` 工具与门禁放宽后的历史候选重测唤醒；`cmd_campaign_run.go` 未物理隔离代理 GPU 与 MCP GPU 可见性；`examples/maca_adapter` 与 `examples/aka_share_kit` 缺 C600 分层早停适配器及纯标准库急救函数。

## 目标

1. 在 `L0`（`crates/karsi-core`、`internal/patch`、`kb/`）完善 MACA 双编译链资源解析、沉淀 C600 负向知识卡与工具链用法，并增加带可选头部字段的纯文本补丁提案解析器。
2. 在 `L2`（`internal/gateway`）实现硬配额 429 快速失败与工具参数 JSON 畸形时的单次免工具纯文本 `SEARCH/REPLACE` 补交恢复。
3. 在 `L1/L3`（`internal/tools`、`internal/campaign`、`internal/search`、`internal/mcp`）实现零配额 `campaign_restore_parent` 工具（受 `Server.Roots` 隔离）、失败草稿保留提示与门禁放宽历史候选重测唤醒。
4. 在 `L4` 与配套套件（`cmd/kernel-agent-rsi`、`scripts/`、`examples/maca_adapter`、`examples/aka_share_kit`）实现代理禁卡/评测剥钥双向隔离、脱敏 `responses` 配置模板、C600 `quick(3 smoke) -> ABBA(21)` 分层适配器（含 `probe-session`）及纯标准库 `aka_share_kit` 函数升级。

## 非目标

- 不锁定单文件局部修补（保留跨形状桶路由合成与多文件演进能力）。
- 不在仓库中写入任何企业内网域名、容器 IP、真实密钥或用户主目录路径。
- 不改动 `internal/store` 的 SQLite 表结构（重测门禁签名复用既有 `dedup_key` 字段）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：网关归属 `internal/gateway`，工具面归属 `internal/tools` / `internal/mcp`，探针归属 `internal/probe`，SQLite 存储归属 `internal/store`，子进程环境隔离复用 `internal/proc`。
- 保持 `CGO_ENABLED=0` 静态编译（允许纯 Go `modernc.org/sqlite`）与纯标准库 Python 桥接脚本；遵守 `C9` 零孤儿导出与 `Server.Roots` 越界/软链接拦截。
- 相同门禁下重复提交仍须触发 0 配额 `StuckBreaker`（保留 `normative_rsi_closure_test.go` 既有断言）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `internal/gateway` 实现硬配额 429 快速失败与单次免工具补交 | 统一收口出站 LLM 容错，避免浪费重试等待或整轮报废 | 在各调用方各自解析 400/429：违反网关单一归属且易遗漏流式错误 |
| `campaign_restore_parent` 显式恢复而非失败即强制回滚 | 保留草稿供弱模型原地微调，换方向时原子恢复父源码 | 每次未晋级即覆盖工作树：丢失已定位上下文并抬高重复改写开销 |
| 用 `GateSignature` 写入 `DedupKey` 支持门禁放宽唤醒 | 零 schema 迁移，兼容既有 SQLite 账本并保留同门禁去重 | 修改 SQLite 表加列：需升级 `SchemaVersion` 与迁移测试 |
| C600 适配器保留 `SMOKE(3) -> ABBA(21)` 分层早停 | 先用 3 个分流代表形状秒级筛查，通过再跑 21 点 ABBA | 照搬魔改版全量 21 点硬跑：单次候选浪费大量 GPU 时间 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 解析/KB/补丁 | P2 `L2` 网关容错与补交 | P3 `L1/L3` 恢复与门禁唤醒 | P4 `L4` 隔离/适配器/共享包 |
|---|---|---|---|---|
| 1 L0 资源解析、KB 与补丁提案 | X | | | |
| 2 L2 网关硬配额与纯文本补交 | X | X | | |
| 3 L1/L3 恢复父源码与重测唤醒 | X | | X | |
| 4 L4 双向隔离、C600 适配与共享包 | X | X | X | X |

## 验收标准

1. 当输入包含 `MTregisters`/`STregisters`/`group_segment_fixed_size`/`Function properties for` 与 spill 字节时，`karsi-verify` 与 `internal/verify` 准确提取函数名、寄存器、共享内存并置 `has_spills=true`；新 KB 卡通过结构校验与 `aka_rsi_kit.py export-wiki` 且在非 MACA 架构下被否决门隔离；`ParseTextEditProposal` 准确解析可选头部字段与 `SEARCH/REPLACE` 块并拒绝非法块。验证：`cargo test --workspace`、`go test ./internal/verify/... ./internal/patch/...`。
2. 当网关返回硬配额 429 时立即失败不重试，临时 429 保持退避重试；当带工具请求返回畸形 JSON 参数错误时，单次免工具纯文本请求产出校验后的 `RepairedSource`。验证：`go test ./internal/gateway/...`。
3. 当调用 `campaign_restore_parent` 时原子恢复父源码并受 `Server.Roots` 隔离（越界/软链拒收）；当门禁放宽（或 `guardrail` 单点拒收但整体达标）时允许重测历史哈希，同门禁重交仍触发 `StuckBreaker`。验证：`go test -race ./internal/tools/... ./internal/campaign/... ./internal/search/... ./internal/mcp/...`。
4. 当运行 `campaign run` 时代理进程收到 `*_VISIBLE_DEVICES=-1` 而 MCP Server 保留真实卡且评测子进程剥离密钥；C600 适配器与 `aka_share_kit` 全部单测及 `make test && make test-race && make check && ./bin/kernel-agent-rsi leak-check .` 全部通过。验证：上述命令退出码 0。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 `crates/karsi-core`、`internal/patch`、`kb/` | 1 |
| M2 | P2 `internal/gateway` 与 `cmd_rsi.go` | 2 |
| M3 | P3 `internal/tools`、`internal/campaign`、`internal/search`、`internal/mcp` | 3 |
| M4 | P4 `cmd_campaign_run.go`、`scripts/`、`examples/maca_adapter`、`examples/aka_share_kit`、审查与归档推送 | 1–4 |

## 待决定

- 无（按默认值执行）。
