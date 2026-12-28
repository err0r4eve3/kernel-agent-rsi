# 实验度量可信度修复与十项账本修复合入

状态：实现中　日期：2026-12-28　时间预算：1 个会话

## 问题

W1–W5 真机实验里，审计 `11/11` 通过，但 8 场中 5 场 Token 记账为 0，一场 381 秒空等没有告警，消融把测量失败记成贡献 0，知识卡含有被测算子的线索且没有披露，dsa 搜索内加速比高出复测 16–23%。每个被墙钟切断的会话都丢掉最后一次模型请求。十项账本与晋级修复停在未提交状态。

## 目标

1. 合入十项账本与晋级修复，并让新测试在满载机器上稳定。
2. `internal/gateway` 记录每次模型请求的 Token 用量，启动器在会话被杀时用它补账；`internal/search` 审计发现漏记就失败。
3. `internal/datarsi` 对单次长空等告警，并按加速比之比计算搜索内偏高。
4. `internal/search` 消融区分“没测成”和“贡献 0”。
5. `internal/kb` 标出与当前算子同题的知识卡，战役披露它们，并支持按配置屏蔽。
6. `internal/gateway` 在墙钟尾段关闭思考，让最后的请求能在截止前返回。

## 非目标

- 不新增 CLI 子命令、CLI flag、MCP 工具（`internal/tools` 注册表保持原样），不升级 SQLite Schema。
- 不占用 winHome GPU（另一代理正在跑 W6L），不重跑 W1–W5。
- 不恢复全程思考上限（`74325b5` 已决定放开）。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 与 `L0→L4` 下三角依赖；`CGO_ENABLED=0`；`make test-race`、`make check` 通过。
- 工具定义仍在 `internal/tools`，注册表保持原样。
- 旧账本仍可读取；旧战役漏记 Token 时审计如实失败。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 用网关用量补会话账 | 会话被杀时没有 `result` 事件，网关仍看得到每次响应 | 延长退出宽限期：上游中途用量全为 0，仍拿不到 |
| 知识卡保留，改为披露加可选屏蔽 | 生产战役需要这些知识，评测需要知道分数是否受提示影响 | 删除卡片内容：损失有效知识 |
| 只在墙钟尾段关闭思考 | W4 首轮长思考产出最好的 dsa 内核，损失集中在末尾请求 | 全程限额：上游忽略 `budget_tokens` |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` | P2 `internal/kb` 同题标记 | P3 `internal/datarsi` 指标 | P4 `internal/gateway` 尾段 | P5 `internal/search` 消融 | P6 用量对账链 |
|---|---|---|---|---|---|---|
| 1 合入十项修复 | X | | | | | |
| 5 同题知识卡 | | X | | | | |
| 3 停顿与偏高告警 | | | X | | | |
| 6 尾段关闭思考 | | | | X | | |
| 4 消融区分未测 | | | | | X | |
| 2 Token 记账 | X | | X | X | | X |

## 验收标准

1. 当会话被墙钟杀掉且日志用量全为 0 时，`sessions.jsonl` 写入网关用量，审计对账通过；网关也没有用量时审计失败。验证：`go test ./cmd/kernel-agent-rsi ./internal/search ./internal/gateway`。
2. 当只有一个 381 秒空等时，停顿告警为真；加速比 5.575 复测为 4.52 时产生偏高动作。验证：`go test ./internal/datarsi`。
3. 当去掉一处改动后测量失败时，`marginal_gain_pct` 为 null 且写明原因。验证：`go test ./internal/search`。
4. 当算子为 `dsa_sparse_attention` 时，启动回复列出同题卡；配置屏蔽后，推荐、`kb_search`、`kb_get` 都拿不到该卡。验证：`go test ./internal/kb ./internal/search ./internal/mcp`。
5. 当剩余墙钟短于收尾窗口时，网关发出的请求关闭思考；窗口外保持原样。验证：`go test ./internal/gateway`。
6. 当全部改动合入后，系统通过全量门禁并退出 0。验证：`make test`、`make test-race`、`make check`。

## 待决定

- 无（用户指令“全部修”）。
