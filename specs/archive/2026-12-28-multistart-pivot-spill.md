# 多起点折半集中投入、连续更慢强制换结构与寄存器溢出优先消除

状态：已交付　日期：2026-12-28　时间预算：1 个会话

## 问题

`cdro` 单场 1800s 战役（`o1-chunk_delta_rule_output`）确认加速比仅 `5.78x` 且含 `528` 字节寄存器溢出（历史 0 溢出版本达 `8.62x`），期间连续 8 次正确提交慢于父代。现有 `campaign run --workers` 按 shape 分桶而非按并行结构竞争；连续换方向提示仅覆盖编译/正确性硬失败，未覆盖连续“正确但更慢”；溢出诊断在 `GAIN`/`PASS_FASTER` 上不够靠前且 `SPILL_CLIFF` 处方仍含易诱发 `tl.static_range` 展开的表述。

## 目标

1. `internal/store` 支持活跃战役原位单调上调预算（墙钟、提交数、GPU 秒数），已关闭战役拒绝改写且跨进程读回一致。
2. `internal/rsi` 与 `internal/profiler` 在连续 3 次正确但更慢时产出强制换结构 rubric，并修正 `SPILL_CLIFF` 处方去掉展开循环误导。
3. `internal/search` 在 `n_spills > 0`（含 `GAIN`/`PASS_FASTER`）时置顶提示动态 K 分块并警告 `tl.static_range` 展开加剧溢出；提供多起点并行结构种子分派、阶段一暂停择优、落后者放弃关闭与优胜者原位续预算。
4. `cmd/kernel-agent-rsi` 的 `campaign run` 原生编排多起点折半（前半程并行探索不同并行结构，后半程集中续跑最优起点并收尾确认），经本地全量门禁并在 `winHome` RX 7900 XTX `cdro` 完成 `3×600s + 600s` 真机验证。

## 非目标

- 不新增 CLI 子命令、CLI flag 或 MCP 工具（`internal/tools` 注册表保持原样，CLI flag 总数保持 `<= 320`）。
- 不升级 SQLite Schema，不修改 Rust `karsi-verify` 校验核或 Go↔Rust IPC。
- 不将等 GPU 锁排队时间移出墙钟/GPU 预算（仍待用户单独拍板）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 与 `L0→L4` 下三角分层及规范包归属：存储收口 `internal/store`，原子写与文件锁复用 `internal/proc`，GPU 锁与调度复用 `internal/scheduler`，网关计量复用 `internal/gateway`，工具定义保持 `internal/tools`。
- 保持 `CGO_ENABLED=0`、`make test`、`make test-race`、`make check`（`A1–A10`、`C1–C19`、`leak-check`）全绿。
- 所有 `<hint>` 建议工具须在聚焦 MCP 模式可达；内置结构种子不含具体算子名或芯片专属助记符。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 原位续预算复用 `campaign start` 与 `OptimizeConfig.MultiStart` | 零新增 CLI 子命令与 flag（当前已卡满 320 上限） | 新增 `campaign multistart` 子命令或 `--starts` flag：突破 320 上限且违反零新参数约定 |
| 阶段一落后者走 `Finish(Stop+Abandon)`，优胜者原位续跑 | 保留工作区/会话/网关审计且 0 次落后者复测开销 | 前 3 场各自确认后开第 4 场：多 3 次复测且丢失优胜场原位连续上下文 |
| 溢出提示置顶且连续 3 次更慢单独设 rubric | 防止被 `ClampHints` 3 条上限或 `rubric` 截断挤掉 | 仅改 `campaign_prompt.md`：长对话中易被忽略且缺乏按次触发约束 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` 账本原位续预算 | P2 `internal/rsi` 与 `profiler` 规则处方 | P3 `internal/search` 溢出提示与多起点控制面 | P4 `cmd/kernel-agent-rsi` 折半编排与真机验证 |
|---|---|---|---|---|
| 1 账本原位续预算 | X | | | |
| 2 连续更慢与溢出处方 | | X | | |
| 3 溢出提示与多起点择优 | X | X | X | |
| 4 折半编排与真机验证 | X | X | X | X |

## 验收标准

1. 当对活跃战役调用 `ExtendCampaignBudget` 后跨连接读回预算并提交，且对已关闭战役或已有提交后的缩预算调用拒绝时，账本状态正确。验证：`CGO_ENABLED=0 go test ./internal/store -run TestExtendCampaignBudget`。
2. 当提交序列出现连续 3 次 `PASS_SLOWER_THAN_PARENT` 时，`DiagnoseCampaignSubmissionsWithPolicy` 返回 `pivot-structure-after-three-slower` rubric；遇编译失败或 `GAIN` 清零；`SPILL_CLIFF` 处方提示动态分块并警告 `tl.static_range`。验证：`CGO_ENABLED=0 go test ./internal/rsi ./internal/profiler`。
3. 当 `n_spills > 0`（含 `GAIN`/`PASS_FASTER`）或连续 3 次更慢时，`quickEvalReport`、`buildSubmissionHintsWithContext` 与 `NextStep` 均置顶输出相应指引；`PrepareMultiStart`、`SettleStage1AndExtendWinner` 完成克隆、择优、落后者放弃与优胜者续时，且全部子战役 `Audit` 通过、`Export` 可写回确认优胜内核。验证：`CGO_ENABLED=0 go test ./internal/search -run 'SpillElimination|ThreeConsecutiveSlower|MultiStart'`。
4. 当真实 CLI 运行多起点折半模式并跑完本地全量门禁与 `winHome` RX 7900 XTX `cdro`（`3×600s + 600s`）后，全量门禁通过、子战役 `campaign audit` 全过且报告经 `research-report-audit.py` 校验。验证：`make test && make test-race && make check` 与 `scratch/2026-12-28-multistart-cdro/report.md`。

## 待决定

- 已定：内置到 `campaign` 控制面与 `campaign run` 启动器（到期暂停不收尾 + 账本原位续时 + 落后者放弃关闭）。
- 已定：内置 3 类通用正交并行结构种子，并支持 `OptimizeConfig.MultiStart.Structures` 覆盖。
- 已定：本地门禁通过后，直接在 `winHome` RX 7900 XTX 上用 `cdro` 跑一轮 `3×600s + 600s` 真机验证。
