# 默认原生 Profiler 与事前事后消融

状态：已交付　日期：2026-12-24　时间预算：1–2 个会话（估计 3–5 小时）

## 问题

`campaign` 开局只尝试基线画像，新冠军没有画像，Agent 盲改热点。`purpose="ablate"` 单趟先父后子计时，`±10%` 漂移会淹没 `5%` 的阶段上界，也不识别死代码消除。`campaignRunConfig` 关闭了事后消融，叠加后失效的改动会进入最终交付。

## 目标

1. 新 `score` 冠军产生后，引擎自动采集画像并在 `campaign_next` 显示。配置了原生后端时用原生画像，否则降级到常驻进程或 `profile_cmd`。
2. `purpose="ablate"` 免扣提交名额，用 `>=3` 对交替计时，并对疑似死代码消除告警 `DCE_SUSPECTED`。
3. 收官复测前自动剔除拖慢冠军的改动块，`campaign export` 校验写出文件的 SHA-256。

## 非目标

- 关闭框架功能做对比实验大矩阵，或解冻 `internal/orchestrate`。
- 修改已封存的历史账本和官方评测脚本。
- 事后消融的 `add-one-in` 定价。留一法加整体配对复核已能判定去留，加入法使计时次数翻倍，放入想法池。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 分层：预算记账在 `internal/store`；画像复用 `internal/profiler`；配对计时与 `.text` 比较复用 `internal/funnel`；编排在 `internal/search`；GPU 占用沿用现有设备锁，不另起 `internal/scheduler` 队列。
- 同一源码先 `quick` 后 `score` 免费的规则保持不变（读自 `internal/store/submission_store.go`）。
- `confirm` 在预算用尽后仍可运行；收官消融在 `confirm` 作业内执行，GPU 时间记在该作业上。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `ablate` 免名额，同时移出“同源码 `score` 免费”的判定，并设每战役 12 次免费上限 | 两条免费规则叠加时，先 `ablate` 再 `score` 可绕过提交预算 | 只免名额：`max_submissions` 失效 |
| launcher 与 Stop hook 按“已扣名额 + 免费消融次数”判断进展 | 免名额的消融不增加 `submissions_used`，会被误判为空转而退出 | 沿用 `submissions_used`：只做消融的会话被终止。全部提交行数：`NOISY` 后可无限免费重试 `score`，空转保护失效 |
| 收官消融放在 `confirm` 作业内，复用 `runOptimizationDropout` | 预算用尽后只有 `confirm` 可入队，launcher 又总在预算用尽后收官 | 单独入队：预算用尽时被拒 |
| 跳过消融时写明原因 | 现有实现遇到超过 800 行或改动块不在 2–8 个时静默跳过 | 静默跳过：报告看不出是否做过 |
| 只剔除有害的改动块，容差取 `0.5%` 与 A/A 噪声底的较大值 | 中性改动可能保护用例未覆盖的输入 | 剔除全部无收益改动：少量用例证明不了改动多余 |
| 画像失败时逐级降级并写明原因，不阻塞评测 | winHome 的 WSL2 没有 `/dev/kfd`，`rocprofv3` 无输出；部分环境没有 PMU 权限 | 画像失败即报错：诊断拖垮主流程 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/search` 冠军画像 | P2 `internal/store` 名额规则与 ABBA 消融 | P3 `confirm` 内收官消融与导出校验 |
|---|---|---|---|
| 1 冠军画像 | X | | |
| 2 免名额配对消融 | | X | |
| 3 收官消融与导出校验 | | X | X |

## 验收标准

1. 当新 `score` 冠军产生且配置了任一画像途径时，系统采集该冠军画像并在 `campaign_next` 返回，`submissions_used` 不变；画像失败时评测结果不变。验证：`go test ./internal/search/...` 与 winHome 实测。
2. 当提交 `ablate` 时，前 12 次 `submissions_used` 不变；当同一源码随后提交 `score` 时，系统扣 1 次。验证：`go test ./internal/store/...`。
3. 当提交 `ablate` 时，系统执行 `>=3` 对 交替计时并返回离散度；当代码量骤降超阈值时返回 `DCE_SUSPECTED`。验证：`go test ./internal/search/...`。
4. 当会话只提交 `ablate` 时，launcher 与 Stop hook 计为有进展。验证：`go test ./cmd/kernel-agent-rsi/...`。
5. 当预算已用尽且冠军含多处改动时，收官仍执行消融；剔除后的源码未通过复测时，系统改测原冠军；跳过时报告写明原因。验证：`go test ./internal/search/...`。
6. 当导出文件的 SHA-256 与账本不一致时，`campaign export` 报错且不留下目标文件。验证：`go test ./internal/search/...`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M0 | 在 winHome 核验 `rocprofv3` 可用性与单次画像耗时 | 1 |
| M1 | 名额规则、空转判定与回归测试（同一提交） | 2, 4 |
| M2 | 交替配对消融、离散度与 `DCE_SUSPECTED` | 3 |
| M3 | 冠军画像、收官消融、导出校验与 winHome 冒烟 | 1, 5, 6 |

## 待决定

- 无
