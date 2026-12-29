# Hyperloom Multi-Branch 文献补齐与三项并行机制接入

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

`docs/references.md` 仅收录了 2026-12-21 的 KernelForge，缺同批 Hyperloom Multi-Branch 与 Enablement 博客。工程实现存在三处缺口：出队顺序为 FIFO `ORDER BY seq`，并发下 `quick`/`ablate` 可挤占 `score`/`confirm`；`MultiStart` Stage-1 淘汰分支直接 `Stop+Abandon`，跨子战役互补 `score` 核无法进入 Stage-2/收尾分段路由合成；并发 Worker 缺在途意图广播与单 Worker 在途探索积压上限，易撞车或阻塞队列。

## 目标

1. 在 `L0`（`internal/store`）提供单一决策级出队优先级排序，供认领与排队列表共用。
2. 在 `L1`（`internal/campaign`）让 `Ledger.Pump` 对齐决策优先级，消除 worker 命名/熔断与认领顺序分叉。
3. 在 `L3`（`internal/search`）镜像非父优胜场的 `multi_start_plan.json`，实现跨 `MultiStart` 同身份未篡改兄弟场 `score` 遗产回收与合成闭环，并增加并发 Worker 在途意图可见性（`in_flight` + `[TeamIntent]`）与单 Worker 在途探索上限 2。
4. 在 `docs/references.bib` 与 `docs/references.md` 补齐两篇 Hyperloom 博客记录并通过 `citation-check`。

## 非目标

- 不升级 SQLite SchemaVersion（保持 Schema 16），不新增 CLI 子命令/flag 或 MCP 工具。
- 不改动 `internal/store.DB.ListSubmissions` 的 `ORDER BY seq` 语义，不引入跨场 `quick` 热态耗时与冷态 `rootBase` 混除。
- 不改动主工作区未提交的审查文件，不在单代理（`WorkerID == ""`）上限制在途探索数。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 严格下三角：持久化与队列排序归 `internal/store`，资源调度与锁归 `internal/scheduler`，子进程隔离、锁与原子写归 `internal/proc`，架构归一（`verify.SameArch`）归 `internal/verify`，延迟降幅换算归 `internal/memory`，工具面归 `internal/tools`，探针归 `internal/probe`，LLM 网关归 `internal/gateway`。
- 不新增孤儿持久化 `.json`/`.jsonl` 文件名，复用已有 `multi_start_plan.json`、`team_inbox.json` 与 `campaign_sources`（读写闭环），保持 `C20`（D1/D2/D3）零新增违例、`A1–A10` 与 `C1–C20` 全绿。
- `<hint>` 仅点名白名单可达工具（`campaign_result`、`campaign_submit`）；跨 `MultiStart` 回收强制校验同 `BaselineSHA256`、同 `Cases`、同扩展名、兼容架构、`VerifySealed` 通过、已完成 `PurposeScore`、正确性通过、完整逐 case 耗时与源码 SHA256 一致。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `queuedSubmissionPriorityOrder` 收口在 `internal/store`，同时供 `ClaimNextSubmission` 与 `ListQueuedByPriority` 使用 | 消除 `divergent-copies`，保证 `Pump` 与 worker 认领同一提交 | 改 `ListSubmissions` 默认排序：破坏审计/统计按时间序遍历的契约 |
| 跨 `MultiStart` 回收仅接 `PurposeScore` 并经 `VerifySealed` 与全量身份锚点校验 | 遵守 `incomplete-identity`/`absence-as-pass` 红线，禁混用单次热态 `quick` | 回收 `quick` 或跳过封存校验：引入冷热混除与篡改传播风险 |
| 单 Worker 在途探索上限 2 仅限 `WorkerID != ""` 的 `quick`/`ablate` | 防止单一并行 Worker 占满队列，不阻塞决策级 `score`/`confirm` 与单代理批量测试 | 全局限制或连 `score`/`confirm` 一并限流：破坏现有单代理用例与晋级通路 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0 队列优先级 | P2 L1 账本调度对齐 | P3 L3 跨分支遗产合成与意图协同 | P4 文献总账登记 |
|---|---|---|---|---|
| 1 L0 决策级出队优先级 | X | | | |
| 2 L1 账本调度对齐 | X | X | | |
| 3 L3 跨分支遗产合成与在途意图协同 | X | X | X | |
| 4 文献总账登记 | | | | X |

## 验收标准

1. 当 `ablate`、`quick`、普通 `score`、`bucket_router_synthesis` `score`、`confirm` 依次入队且预算将耗尽时，`ListQueuedByPriority` 与连续 `ClaimNextSubmission` 严格按 `confirm -> synth-score -> score -> quick -> ablate` 出队，且预算耗尽后 `confirm` 不被前置 `quick` 阻塞。验证：`CGO_ENABLED=0 go test -timeout 120s ./internal/store`。
2. 当 `quick` 先入队、`score` 或 `confirm` 后入队且尚未派发 worker 时，`Ledger.Pump` 按最高优先级提交命名 worker 作业并优先评测。验证：`CGO_ENABLED=0 go test -timeout 120s ./internal/campaign`。
3. 当 3 起点 `MultiStart` 的非父分支 `ms-s2` 胜出且已淘汰的 `ms-s3` 持有互补同身份 `score` 核时，`multi_start_plan.json` 镜像至 `ms-s2`、收尾合成并经 `campaign_sources` 封存闭环达 `CONFIRMED` 且 `AuditCampaign` 全项通过；基线 SHA/Cases/仅 `quick`/篡改负例返回 0 条；并发 Worker 2 的 `Next()` 与回执看到 Worker 1 的 `in_flight` 与 `[TeamIntent]`（`team_inbox.json` 读写闭环），Worker 1 第 3 个未完成 `quick` 被拦而 `score` 放行。验证：`CGO_ENABLED=0 go test -timeout 120s ./internal/search`。
4. 当新增两条 Hyperloom 博客 BibTeX 与索引行后，`citation-check` 无 `NOT_RUN`/错配/撤稿/跨 ID 冲突（博客条目 `not_found` 属预期且已对照原文核验）且 `make check`、`go run ./scripts --classes` 全绿。验证：`python3 ~/.agents/skills/citation-check/scripts/check_citations.py docs/references.bib --json scratch/2026-12-29-hyperloom-multibranch/citation_check.json --cache scratch/2026-12-29-hyperloom-multibranch/citation_cache.json && make check && go run ./scripts --classes`。

## 待决定

- 已定：默认开启决策级出队优先级、跨 MultiStart 同身份 score 遗产合成与并发 Worker 在途探索上限 2。按默认值执行。
