# 战役摩擦契约防噪、即时辅助回执、Trace 核验与防污染棘轮闭环

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 1.5–2.5 小时）

## 问题

在 `a37e22e` 与 `e18d8c1` 落地基础摩擦表与配对消融后，对照 Gemini RSI 摩擦捕获深度研究仍余四处关键缺口：（1）`campaign_friction` 对未知 `kind` 枚举硬抛校验错误（一旦抱怨本身报错模型便放弃重试），缺少 `pattern_key`（`area.symptom`）、`what_i_tried` 与 `workaround` 症状字段，且命中已解决同类摩擦时未回传 `Agent Assist` 已知绕道指引；（2）`ObserveToolError` 未过滤 4xx 客户端参数/Schema 拼写错误，重复拼写错会污染摩擦库并误弹追问 `<hint>`，且引擎缺少 `StuckDetector`（重复相同源码哈希与 A-B-A-B 震荡检测）；（3）`audit-trajectory` 未对照 SQLite 原始提交记录核验抱怨证据（防 Oodle 式记混参数乌龙），未输出 TeamRetro 修复海拔（`tool_code` 优先于提示词）及 `EfficiencyGate` 门禁；（4）`Dream` 未隔离未过验证的 `provisional`/`CONTROL_ONLY` 记录（VaG 防跨轮次蒸馏污染），且活跃经验缺少 Ratchet 容量上限 $C$、最小试验数 $N_{\min}$ 负贡献淘汰与裁判假阳性率致死阈值校验。

## 目标

1. `internal/store` 与 `campaign_friction` 支持永不拒收（未知 `kind` 自动归入 `other`）、两级规范化 `pattern_key`（`area.symptom`）、`what_i_tried` 与 `workaround` 持久化，命中已解决同 `signature`/`pattern_key` 时当场返回 `Agent Assist` 指引，且 `karsi-rsi friction-export` 导出与 `claude-rsi` 同构的完整症状契约字段。
2. `ObserveToolError` 严格跳过畸形 JSON、禁用工具与越界路径等客户端策略拒绝错误（零入库、零 `<hint>`，单次参数拼写错保持零追问、重复未知字段仅按 `2^k` 追问 Schema 歧义），并在 `submissionFrictions` 内置 `StuckDetector` 捕获重复同哈希提交与 A-B-A-B 源码震荡。
3. `internal/rsi` 实现 VaG 蒸馏防污染隔离（`DeterministicSynthesizer` 剔除未验证/`provisional`/`CONTROL_ONLY`/`VOID` 记录）与 Ratchet 非发散控制器（活跃容量上限 $C$、满 $N_{\min}$ 试验负贡献淘汰 $\hat{c}(s) \le -\tau$ 及裁判假阳性率边界 $\pi_\tau = (1-\tau)/2$ 校验）。
4. `karsi-rsi audit-trajectory` 对照 SQLite 原始提交账本核验 Agent 抱怨证据（剔除或降级不存在/不匹配的乌龙归因），为跨战役复发摩擦标注推荐修复海拔（`tool_code > guard > lint > gate > prose`）并联动 `harness.CheckCandidateEfficiencyGate` 门禁校验。

## 非目标

- 用中间件事后剥离历史上下文标签或在会话中途动态增删 MCP 工具列表（破坏前缀 KV-Cache）。
- 解冻 `internal/orchestrate` 自研代码代理，或修改已封存的历史只读战役账本（Schema 5–8 只读兼容保持不变）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：`campaign_frictions` Schema 9 兼容迁移与只读旧库列探测收口在 `internal/store`；工具 Schema 定义在 `internal/tools`；VaG 过滤与 Ratchet 控制器在 `internal/rsi`；整轨成本门禁复用 `internal/harness`；轨迹证据核验与海拔路由在 `internal/datarsi`；4xx 过滤、`Agent Assist` 与 `StuckDetector` 在 `internal/search` 及 `internal/mcp`；子进程走 `internal/proc`；探针走 `internal/probe`；调度走 `internal/scheduler`；不新增 `internal/gateway` HTTP 出口。
- 全部代码变更须通过 `make test`、`make test-race`、`make check`（`arch_lint.sh`、`real_boundary_audit.sh`、`karsi-verify leak-check .`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `campaign_friction` 去掉 `kind` 硬枚举拦截、未知值归入 `other`，同签名已解决项当场回传 `Agent Assist` | 抱怨失败会导致模型二次弃报；即时回传已验证绕道指引可在不改代码发版下当场挽救受困战役 | 严格 Schema 枚举拒收或仅单向入库：模型填 `bug`/`feature` 即失败弃报，已知坑反复阻塞 |
| `ObserveToolError` 跳过畸形 JSON/禁用工具/越界路径，单次参数错静默，并加 `StuckDetector` 抓同哈希/ABAB 震荡 | 2026-12-24 核对 `friction_test.go`：畸形 JSON 与策略拒绝属纯噪声不入库，而重复未知字段在 `2^k` 次需追问 Schema 是否漏标；同源码折返由僵局检测器捕获 | 所有 `isError: true` 一律无差别追问或把重复未知字段彻底屏蔽：前者刷屏，后者漏掉真实 Schema 缺陷 |
| `Dream` 执行 VaG 提交前隔离，配合 Ratchet $(C, N_{\min}, -\tau)$ 双杠杆与 $\pi_\tau = (1-\tau)/2$ 裁判边界 | 阻断有缺陷/未验证记录进入 L1 后参与下轮蒸馏的不可逆污染链（`arXiv:2608.05810`），保证经验池非发散（`arXiv:2605.19576`） | 先入库后清理或小样本（$N<20$）激进淘汰：跨代污染无法回滚，小样本霍夫丁偏差误杀好卡片 |
| `audit-trajectory` 先对账 SQLite 原始提交再生成海拔路由准则并接入 `CheckCandidateEfficiencyGate` | 模型自归因准确率仅约 11% 且易记混参数；海拔路由优先推工具 Poka-Yoke 防呆，效率门禁防 Caveman Paradox | 盲信自由文本自归因直改提示词：被乌龙报案误导且易引发整轨 Token 膨胀 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` + `internal/tools` + `cmd/karsi-rsi` 容错症状契约与 `Agent Assist` 查询 | P2 `internal/search` + `internal/mcp` 4xx 防噪过滤与 `StuckDetector` | P3 `internal/rsi` VaG 蒸馏防污染与 Ratchet 非发散控制器 | P4 `internal/datarsi` Trace 对账、海拔路由与 `EfficiencyGate` 联动 |
|---|---|---|---|---|
| 1 永不拒收症状契约、`Agent Assist` 与同构导出 | X | | | |
| 2 4xx 错误防噪过滤与 `StuckDetector` 僵局检测 | X | X | | |
| 3 VaG 蒸馏隔离与 Ratchet 非发散控制 | | | X | |
| 4 Trace 原始对账、海拔路由与 `EfficiencyGate` 联动 | X | X | X | X |

## 验收标准

1. 当以未知 `kind`（如 `"tool_bug"`）及 `tried`/`workaround`/`pattern` 调用 `campaign_friction` 时，系统不报错并归入 `other`/`tool-failure` 持久化，命中已解决同模式记录时返回非空 `assist` 指引，且 `karsi-rsi friction-export` 输出含 `pattern_key`、`recurrence_count`、`target_altitude`、`what_i_tried`、`workaround`。验证：`go test ./internal/store/... ./internal/tools/... ./internal/search/... ./cmd/karsi-rsi/...`。
2. 当 MCP 工具发生畸形 JSON、调用禁用工具或越界路径错误时，`ObserveToolError` 不写入 `campaign_frictions` 且不返回追问 `<hint>`（单次未知参数亦零 `<hint>`）；当提交出现重复相同 `SourceSHA256` 或 `A-B-A-B` 震荡时，`submissionFrictions` 自动记录 `stuck-loop` 摩擦。验证：`go test ./internal/mcp/... ./internal/search/... ./cmd/kernel-agent-rsi/...`。
3. 当 `DeterministicSynthesizer` 输入含 `provisional`/`CONTROL_ONLY`/`VOID` 记录时自动剔除不入 L1，且 `rsi.RatchetEvict` 在超出容量 $C$ 或试验数 $\ge N_{\min}$ 且贡献 $\hat{c}(s) \le -\tau$ 时淘汰劣化项并拒绝 $\rho_{F \to P} \ge (1-\tau)/2$ 的不安全裁判。验证：`go test ./internal/rsi/...`。
4. 当 `karsi-rsi audit-trajectory` 审计含摩擦的账本时，系统核对被引用 `Submissions` 真实存在性与状态（失配项标 `trace_verified=false` 不升格准则），为有效跨战役复发摩擦输出推荐修复海拔并调用 `harness.CheckCandidateEfficiencyGate` 验证候选修改无 Caveman Paradox 退化。验证：`go test ./internal/datarsi/... ./internal/harness/...`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `internal/store` Schema 9 兼容迁移（`pattern_key`/`what_i_tried`/`workaround`/`raw_kind`，兼容 Schema 5–8 只读审计）、`campaign_friction` 永不拒收 + `Agent Assist` 与 `friction-export` 升级 | 1 |
| M2 | `ObserveToolError` 4xx 参数错防噪过滤 + `submissionFrictions` `StuckDetector`（同哈希重复与 ABAB 震荡） | 2 |
| M3 | `internal/rsi` VaG 蒸馏隔离与 `ratchet.go` 非发散控制器 + `internal/datarsi` Trace 核验、海拔路由与 `EfficiencyGate` 联动 | 3, 4 |

## 待决定

- 已定：活跃经验 Ratchet 默认容量上限 `C=24`、最小淘汰样本数 `N_min=20`（开放评测集推荐 `100`）、淘汰裕度 `tau=0.10`（裁判假阳性上限 `0.45`），同一摩擦跨 `>=2` 场战役复发立项。
