# Kernel Agent v4：Token 效率、速度与长程性能系统级优化

状态：已交付　日期：2026-12-22　时间预算：2 个会话

## 问题

代码审计确认 6 处主瓶颈制约 v3.1 扩展到长程（50–500 步）与慢弱模型场景：`PrefixSession.CommitTurn`（`session.go:70`）超 `maxTurns` 后逐轮滑窗左移会全量击穿 KV 缓存，且冠军切换后未同步新父源码 diff；`hashline_edits` 与约束解码（`json_schema`/`guided_json`）未接入主搜索循环；T1 未走 `MeasureMulti` 合批且明显退化候选仍进 8 进程 T2；`memory.Store` 每轮重复全盘扫 `episodes.jsonl`（O(N²)）；`internal/evo` 与 `internal/store` 的长程记忆/反停滞能力未接线至 `RunOptimize`；缺少 Day-0 零 LLM 旋钮发现与自适应 T2 配对升级。

## 目标

1. 消除 `internal/memory` 重复扫盘并在 `internal/patch` 落地 Day-0 旋钮自动发现与确定性零 LLM 语法预修。
2. 在 `internal/funnel` 与 `internal/adapter` 落地 T1 多 case 合批、T1 退化止损门禁（带 UQ 抽检保底）及收益低于 `2%` 时自适应 T2 升至 `>=8` 对。
3. 在 `internal/gateway` 补齐 `json_schema`/`guided_json` 约束解码（400 自动剥离），在 `internal/scheduler` 补齐多 GPU 槽位并行评测与 CPU 预编译重叠。
4. 重构 `internal/search` 会话与提案引擎：块级 Epoch 压缩保活 KV 缓存、父本增量 diff 同步、`hashline_edits` 极简补丁、Day-0 零 LLM 扫描与废弃预取即时取消。
5. 打通 `internal/search` 长程闭环：接线 `internal/store`（SlowFastPair/ExperienceEdge/Playbook）与 `internal/evo`（BehaviorGrid/EntropicPUCT/岛屿重置/CascadeTier），并实现历史 L2 轨迹 Bandit 先验热启动与叠加版基线直测。
6. 补齐核心 Kernel Agent 指标（单有效候选未缓存 token、每 +1% 收益 token、零 LLM 占比、首轮合法率、SOL% 达成度）与 `bench calibrate-proxy` CLI 及 50 步长程压测。

## 非目标

- 引入 Python 控制面或 CGO（维持 `CGO_ENABLED=0` 与纯 Go `modernc.org/sqlite`）。
- 放宽 T2 进程隔离、ABBA/BAAB 配对、256 MB 冷刷或 Rust `karsi-core` 7 态判决与 Variant Zoo 误差倍率门禁。
- 修改 `internal/relay` 脱敏中继协议或 `internal/tools` 既有 MCP 工具签名。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 L0→L4 下三角依赖与六大规范面：`internal/proc`、`internal/store`、`internal/probe`、`internal/tools`、`internal/gateway`、`internal/scheduler`（读自 `CLAUDE.md` 与 `docs/architecture.md`）。
- 兼容现有 `OpenAICompatProposer`、`ProposalResponse`（`edits`/`param_overrides`/`tune_space`）、`OptimizeConfig` 与全部 CLI 子命令（读自 `cmd/kernel-agent-rsi/main.go`）。
- 交付前必须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`（含 `leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 块级 Epoch 压缩 + 父本 diff 同步替代逐轮滑窗 | 保留 `base` 与本轮块前缀连续性，长程热轮缓存命中维持 >=90%，同时让模型看到真实新父本 | 维持 `history[2:]` 逐轮裁剪：超过 24 轮后每轮击穿全量历史 KV 缓存且父本失真 |
| T1 明显退化止损 + CRC/BettingEProcess 抽检保底 | 跳过约 50%–70% 无望候选的 8 进程 T2，同时保留统计可验证的假阴性上界 | 全量直通 T2：GPU 耗时被退化候选耗尽；无抽检硬砍：无法检测代理漂移 |
| `hashline_edits` + `guided_json` 优先且向后兼容 | 消除 `SEARCH` 原文回显并压降格式报错，400 自动剥离保障内网 LiteLLM 兼容 | 强制破坏性替换 `edits`：破坏现有适配器、测试与不支持 schema 的弱端点 |
| 将已有 `internal/evo` 与 `internal/store` 能力直连主循环 | 复用已测原语实现长程反停滞与跨战役热启动，符合 `L0→L4` 零重复造轮子 | 在 `internal/search` 另起一套进化/记忆结构：制造平行烟囱并违反架构契约 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0 缓存与旋钮 | P2 L1 漏斗加速 | P3 L2 网关调度 | P4 L3 效率内核 | P5 L3 长程编排 | P6 L4 指标与验收 |
|---|---|---|---|---|---|---|
| 1 L0 扫盘消除与旋钮发现 | X | | | | | |
| 2 L1 T1 合批与自适应 T2 | X | X | | | | |
| 3 L2 约束解码与多卡调度 | X | X | X | | | |
| 4 L3 KV 保活与零 LLM 前置 | X | X | X | X | | |
| 5 L3 长程进化与跨战役热启动 | X | X | X | X | X | |
| 6 L4 核心 KPI 与同口径压测 | X | X | X | X | X | X |

## 验收标准

1. 当连续写入并查询 500 条 L2 episode 并扫描含宏/Triton 旋钮的内核时，系统缓存命中查询无重复全盘反序列化且自动产出合法 `TuneSpace`。验证：`go test -race ./internal/memory/... ./internal/patch/...` 及基准测试。
2. 当运行多 case 筛选且候选在 T1 退化或收益低于 `2%` 时，系统 T1 走单次 `MeasureMulti`、按策略跳过/抽检 T2，并对小收益候选自动升至 `>=8` 对。验证：`go test -race ./internal/funnel/... ./internal/adapter/...`。
3. 当端点拒绝 `json_schema`/`guided_json`（HTTP 400）或提交多 GPU 批量候选时，`internal/gateway` 自动剥离缓存并成功重试，`internal/scheduler` 在多槽位并行调度且无竞争。验证：`go test -race ./internal/gateway/... ./internal/scheduler/...`。
4. 当执行 50 步长程会话且父本多次切换、触发 Epoch 压缩与废弃预取取消时，系统保持前缀不变式、正确应用 `hashline_edits` 并显著降低未缓存 token 与输出 token。验证：`go test -race ./internal/search/...`（含 50 步模拟长程压测）。
5. 当长程搜索遭遇停滞或重启续跑时，系统自动触发岛屿重置/`CascadeTier` 升档、加载历史 L2 `Bandit` 先验、写入并召回 `SlowFastPair`/`Playbook` 且叠加版直测固定基线。验证：`go test -race ./internal/search/... ./internal/evo/... ./internal/store/...`。
6. 当运行 `bench calibrate-proxy` 与全套门禁时，系统输出完整新 KPI 且全部检查零失败。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | L0 `memory` 代次缓存、`patch` Day-0 旋钮发现与零 LLM 预修 | 1 |
| M2 | L1 `funnel` T1 多 case 合批、退化止损抽检、自适应 T2 配对数 | 2 |
| M3 | L2 `gateway` 约束解码与 `scheduler` 多卡并行/预编译重叠 | 3 |
| M4 | L3 `PrefixSession` Epoch 压缩与父本 diff、`hashline_edits`、Day-0 扫描与预取取消 | 4 |
| M5 | L3 `evo`/`store` 长程闭环接线、Bandit 热启动、叠加基线直测与反停滞 | 5 |
| M6 | L4 新 KPI、`bench calibrate-proxy` CLI、50 步长程压测与归档 | 6 |

## 待决定

- T1 退化止损默认值：T1 总收益 `<-2%`（非 staged）跳过 T2 并按 `10%` 概率走 CRC 审计？（按默认值执行：开启）
- Day-0 零 LLM 旋钮扫描：检测到可调旋钮时是否在 LLM Turn 0 前自动跑 `max_trials=12` 多保真扫描？（按默认值执行：开启，可 `--auto-day0-tune=false` 关闭）
- 默认编辑与约束解码：优先引导 `hashline_edits` 并对支持端点默认开启 `json_schema`/`guided_json`（400 自动剥离）？（按默认值执行：开启，100% 兼容旧格式）
- 真机对照范围：全部离线测试与 50 步长程压测全绿后，是否同步在 `winHome` RX 7900 XTX 上补跑 1 组同口径 FlashMLA 真机对照？（按默认值执行：先交付代码与离线压测，若 `winHome` 在线再补跑真机对照）
