# 战役摩擦账本：引擎自动记录与 Agent 主动上报

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 2–3 小时）

## 问题

C600 `prefill_dense` 轨迹显示，Agent 已发现缺 `.so` 后缀、`16s` 先读权重再 import 等工作流问题，却静默绕路，账本里没有记录。工具报错只回给 Agent，`internal/mcp/server.go` 的 `wrapToolResultWithHints` 在 `isError` 时丢弃 `<hint>`，因此报错当场无法追问。

## 目标

1. 引擎把工具报错和异常提交自动写入 SQLite `campaign_frictions`，同类合并计数。
2. Agent 随时可用独立工具 `campaign_friction` 上报根因，不扣提交名额；引擎在异常当场用 `<hint>` 追问。
3. `karsi-rsi audit-trajectory` 汇总摩擦，跨战役复发的摩擦输出升层建议；`karsi-rsi friction-export` 导出脱敏的 `friction.jsonl`。

## 非目标

- 由摩擦记录自动修改规则、提示词或门禁。升层只输出建议，改动仍走现有 Gate。
- 采集客户端 shell 报错（本机 Hook）。Codex 默认不运行未受信任的 Hook，第一版只覆盖 MCP 与引擎边界。
- 用固定空档时长判定 Agent 卡住。弱模型思考慢，现有 `agent_stall_alert` 已在审计里覆盖。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 分层：建表与 SchemaVersion 升级收口 `internal/store`；工具参数定义在 `internal/tools`；异常判定在 `internal/search`；审计在 `internal/datarsi`，复用 `internal/rsi` 的 `EnforcerRegistry` 与 `BehavioralRubric`；不新增 `internal/scheduler` 作业和 `internal/gateway` 出口。
- 摩擦写入失败时放行：工具的原始结果和原始报错保持不变，失败原因写 stderr。
- `content[0]` 保持纯 JSON；每次调用最多 3 条 `<hint>`（读自 `internal/tools/registry.go`）。
- 只读审计不迁移旧账本，封存文件的哈希保持不变（读自 `store.OpenReadOnly`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 独立工具 `campaign_friction`，`campaign_submit` 另带可选字段 `friction` | launcher 用 `--no-finish` 隐藏 `campaign_finish`；卡住而没有提交的 Agent 也要能上报 | 只在 `submit/finish` 加字段：卡住时无处可报 |
| 在 MCP 出口统一观察全部 `isError` 结果 | 未知参数、工具关闭等报错在进入 `Dispatch` 之前就返回 | 只在 `Registry.Dispatch` 记录：漏掉前置报错 |
| 按归一化指纹合并；同一提交对同一指纹只计 1 次 | `campaign_result` 会轮询，逐事件记录会虚增 | 每事件一行：重复噪声淹没信号 |
| 提交异常首次出现即追问；工具报错第 2 次同类才追问 | 首次报错多为笔误，报错文本已够用 | 每次都追问：挤占 `<hint>` 名额并诱导空话 |
| 关闭必须写明依据，复发自动重开 | claude-rsi 出现过空说明的“已解决” | 只改状态：无法复核 |
| 导出时脱敏，复用 `relay.Redact` | 账本留在本机，导出文件可能离开内网 | 写入时脱敏：丢掉本机排障所需路径 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` 摩擦表与 MCP 观察口 | P2 `internal/tools` 上报工具与 `internal/search` 追问 | P3 `internal/datarsi` 审计与导出 |
|---|---|---|---|
| 1 自动记录 | X | | |
| 2 主动上报与追问 | X | X | |
| 3 审计、升层建议与导出 | X | X | X |

## 验收标准

1. 当任一 MCP 工具返回 `isError` 且战役账本存在时，系统写入一条摩擦，同类报错合并计数；写入失败时，工具返回内容与未启用时一致。验证：`go test ./internal/store/... ./internal/mcp/...`。
2. 当提交出现 `NOISY`/`CHECK_MEASUREMENT`、失败前耗时 `>=15s`、连续 2 次 T0 拒绝、`quick` 更快而 `score` 无增益或环境失败时，系统记录摩擦并把追问放在首条 `<hint>`；重复读取同一提交时计数不变。验证：`go test ./internal/search/...`。
3. 当 Agent 在 `--no-finish` 会话中调用 `campaign_friction` 时，系统保存记录且 `submissions_used` 不变；缺少证据时拒绝。验证：`go test ./internal/mcp/... ./cmd/kernel-agent-rsi/...`。
4. 当审计对象是没有 `campaign_frictions` 表的旧账本时，系统正常输出且文件字节不变。验证：`go test ./internal/datarsi/... ./cmd/karsi-rsi/...`。
5. 当同一指纹在 2 个以上战役复发时，系统输出升层建议，附通过 `ValidateBehavioralRubric` 的准则（含 `Boundary`）和回归样例要求。验证：`go test ./internal/datarsi/...`。
6. 当运行 `karsi-rsi friction-export` 时，系统输出与 `claude-rsi` 同字段的 JSONL，路径、主机名和密钥已遮盖；普通句子里的名字由 `--mask` 遮盖。验证：`go test ./cmd/karsi-rsi/...`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 摩擦表、合并计数、旧库兼容与 MCP 观察口 | 1, 4 |
| M2 | `campaign_friction` 工具、CLI、提交异常判定与追问 | 2, 3 |
| M3 | 审计汇总、升层建议、导出与 winHome 单轮冒烟 | 5, 6 |

## 待决定

- 无
