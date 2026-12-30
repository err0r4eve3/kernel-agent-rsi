# 经验归因闭环：按采用记分与可重放结算

状态：已交付　日期：2026-12-30　时间预算：1 个会话

## 问题

`recall` 与 `kb_search` 的命中以 `note:`、`ep:`、`kb:` 前缀进入待结算引用，Agent 没有采用也参与奖惩。结算先写 `settled_attribution_at`，再写 playbook、`usage_stats.json` 和 `ratchet_pool.json`；进程在中间退出时，反馈永久丢失。

## 目标

1. 结算判定只做一次，并和 SQLite 内的全部奖惩在同一事务落盘。
2. 文件侧奖惩在进程中断后可以补投，每个计数恰好增加一次。
3. 只有被引用或按 ID 读过的记忆与知识卡参与奖惩。
4. Agent 能低成本引用记忆，并知道记忆需要对照当前源码核验。

## 非目标

- 不改 `pair:`、`pb-`、`exp:` 主动推送内容的记分口径（2026-12-26 的成文决定）。
- 不重算历史计数：旧账本没有区分搜索命中与读取。
- 不新增 CLI flag 与 MCP 工具，不引入向量检索。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4`：资源调度（`internal/scheduler`）不变，表结构只在 `internal/store/schema.sql`，文件锁与原子写只经 `internal/proc`，工具描述在 `internal/tools` 与 `internal/mcp`。
- `usage_stats.json`、`ratchet_pool.json`、`active_context_refs.json` 的旧文件继续可读；Schema 16 及更早的账本只读打开仍可审计。
- `recall` 返回的现有字段不变，只新增字段。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| SQLite 存判定（outbox），文件按投递 ID 去重 | 判定依赖历史最佳等会变的状态，必须先固定 | 先写奖惩后标记：重跑会重复计数，且判定可能改变 |
| 投递 ID 与计数写在同一个文件的同一次原子写里 | 任意时刻退出都能判断是否已投递 | 旁路账本文件：与计数之间仍有丢失窗口 |
| 被引用的项与按 ID 读过的项都记分 | STATUS 里用户给出的口径；两者都是 Agent 的主动动作 | 只认引用（Codex 的做法）：不写引用的代理会完全没有反馈 |
| 曝光使用 `note_hit:`、`ep_hit:`、`kb_hit:` 前缀 | 保留审计轨迹，且不与首屏 `_idx` 混淆 | 丢弃曝光：白盒审计失去依据 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` outbox | P2 `internal/memory` 与棘轮去重 | P3 `internal/search` 采用判定 | P4 工具描述与引用字段 |
|---|---|---|---|---|
| 1 判定一次落盘 | X | | | |
| 2 中断后恰好一次 | X | X | | |
| 3 只奖惩采用项 | X | X | X | |
| 4 低成本引用 | | | X | X |

## 验收标准

1. 当同一提交被多个进程结算时，系统只写入 1 份判定，playbook 与 pair 各计 1 次。验证：`go test ./internal/store ./internal/search`。
2. 当进程在判定提交后、会话状态写入后、usage 写入后、棘轮写入后任一点被杀死时，系统在下一次结算或 `campaign finish` 补投，每个计数恰好加 1。验证：`go test ./internal/search -run TestInterruptedSettlement`（子进程真实退出）。
3. 当 Agent 只搜索到某条记忆时，系统在提交结算后保持它的奖惩计数为 0；当它按 ID 读过或被引用时，计数加 1，并在写入后由 `UsageStats` 与 `LoadRatchetFilter` 按同一引用键读回一致。验证：`go test ./internal/search -run TestOnlyAdopted`。
4. 当已关闭战役存在未投递判定时，`campaign audit` 的 `attribution_settlement` 判为失败。验证：`go test ./internal/search -run TestInterruptedSettlement`。
5. 当 Agent 调用 `recall` 时，系统在每条结果返回可直接填入 `evidence_refs` 的 `ref`。验证：`go test ./cmd/kernel-agent-rsi -run TestMemoryFlywheel`，以及 `make test`、`make test-race`、`make check`。

## 待决定

- 无
