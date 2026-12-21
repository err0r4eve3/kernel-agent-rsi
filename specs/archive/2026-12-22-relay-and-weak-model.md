# 外网顾问中继 + 弱模型护栏（2026-12-22）

与 `2026-12-22-review-fixes-and-real-data.md` 并行。那份规格由另一个代理执行，正在修改
adapter / funnel / search / verdict / brief。本规格只新增文件，接入点是现有的 `--proposer cmd`。

## 目标
1. 人工中继：内网战役状态 → 脱敏、限长的“咨询包” → 用户贴给外网强模型 → 回复贴回 → 解析成假设卡入队。
2. 弱模型按卡执行：`karsi-relay propose` 作为 cmd proposer，把当前卡注入请求，次数用完自动换卡。
3. 弱模型护栏：拒绝整文件重写；拒绝改动受保护区（容差、计时、harness）；限制每次的编辑条数和字节。
4. 结果回填：从 `optimize-summary.json` 按 family 前缀 `H<n>/` 汇总每张卡的结果，进入下一次咨询包。
5. 本地网页入口（`karsi-relay serve`）：看咨询包、粘贴回复、预览卡片、入队、看队列。
6. AKA 导出：把卡导出为可贴进 AKA（DSH 等代理）会话的 Markdown。

## 非目标
- 修改 AKA；联网调用外网模型（内网隔离，由人中继）；第三方依赖。
- 审查报告第 1–7 条（另一个代理负责）。

## 验收
- `go test ./internal/relay/...` 通过：解析容错、脱敏、护栏、换卡、结果回填各有用例。
- 端到端：mock 内层 proposer + 一张卡 → 输出带 `H1/` 前缀 family、整文件重写被拒。
- `go vet`、`make test` 不因本次改动失败。

## 预算
约 3 小时（估计 2–5）。
