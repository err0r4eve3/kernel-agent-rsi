# 代理工具链全量触达、提示词去重优化与代码结构收敛

状态：已交付　日期：2026-12-31　时间预算：1 个会话

## 问题

自治战役（`r4-r3-holdout`、`r5-r4-holdout` 等 16 场 102 步轨迹）与全仓工具面审计暴露三类问题：(1) 代理对工具链触达不完整——默认专注模式（`focusedTools`）屏蔽只读 `read_hashlines` 及 `hashline_edits`；`diag_resource_diff`、`diag_compiler`、`diag_ptxas` 仅收原始 `stderr` 字符串导致禁 shell 会话无法按候选编号调用；超 `4 KiB` 内核在快照中被静默省略却仍提示“源码已内联免读”；`agent_view` 暴露 `.karsi/` 内封禁的 `full_report_path`；纯 PyTorch 基线下单目标 `diag_ir` 与零溢出 `GAIN` 后的 `campaign_sweep(mode="knobs")` 缺少动态 `hint` 触发；(2) 系统提示、启动模板、快照与工具描述四重重复且 `campaign_submit` 等待耗时描述失真；(3) 候选解析、记忆召回/硬件归档与 1,109 行 `cmd_campaign_run.go` 散落重复及薄包装碎文件。

## 目标

1. 收敛 `L0`–`L1` 共享原语与提示词真源：统一 `internal/memory` 召回/硬件证据归档、`internal/tools` 四类候选产物解析契约与工具描述，并在 `internal/harness` 收口单一系统/战役提示渲染器（消除跨包 `strings.Replace` 耦合与四重重复套话）。
2. 打通 `L3` `internal/search` 候选产物解析、回执脱敏与高杠杆提示信号：统一解析源码/IR/编译资源日志/剖析报告虚拟引用，剥离代理侧 `full_report_path` 沙箱陷阱，补齐单目标 `diag_ir`、`diag_resource_diff`、`lint_and_check_patch` 与零溢出旋钮 `campaign_sweep(mode="knobs")` 按需提示。
3. 贯通 `L3` `internal/mcp` 全工具链：开放只读 `read_hashlines`（同步解锁 `hashline_edits`），使 `lint`、`lint_and_check_patch`、`read_hashlines`、`diag_*`、`profile_analyze` 全面支持候选引用（如 `"root"`、`"best"` 或提交编号）与活跃父代默认回退。
4. 收敛 `L4` 代码结构并升级门禁：归并 `cmd_diag_*` 碎文件、拆分 `cmd_campaign_run.go` 多起点/并行分片编排、为超 `6 KiB` 快照生成符号大纲、对齐 `--allow-shell` 系统提示与 CLI 诊断归因，并扩展 `C10`/`C20` 通过全套验证。

## 非目标

- 不新增或删改任何 CLI 子命令、可选 CLI Flag、顶层 MCP 工具名（保持总工具数 22）或 `internal/store` SQLite `SchemaVersion`。
- 不改动算子数值容差或 `karsi-verify` `KP01`–`KP59` 静态规则判定语义。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范归属：子进程与原子写归 `internal/proc`，SQLite 存储归 `internal/store`，架构分类与 Rust IPC 归 `internal/verify`，加速比换算与记忆检索归 `internal/memory`，统一工具处理器归 `internal/tools`，提示表面归 `internal/harness`。
- 保持 `AlwaysOnMaxBytes` 不超 `6144`、`skills/kernel-agent-rsi/SKILL.md` 不超 `6144` B（`C18` 零芯片助记符泄漏）及多起点不少于 `90%`、分片不少于 `92%` 的静态 KV 缓存前缀；执行子进程参数与文档/技能命令字符串反扫（`wiring_audit.py` 与 `TestDocumentedCommandsExist`）及真实 CLI/MCP 子进程端到端调用验证；所有审查发现按 `REVIEW.md` 登记入 `docs/defect-classes.json` 并通过 `C20` 与原生 `leak-check`（0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `focusedTools` 开放只读 `read_hashlines` 并为超 `6 KiB` 快照输出符号大纲 | 让禁 shell 代理对大文件直接获取符号区间与 `line#hash` 锚点，消除“快照省略源码却禁读”断链 | 无条件内联任意大小源码：超大 C++/MACA 内核会撑爆首轮上下文与 `AlwaysOn` 预算 |
| 统一 `CampaignArtifactResolver` 支持源码/IR/编译资源/剖析四类候选引用 | 使禁 shell 会话无需原始 `stderr` 即可按 `"root"`/`"best"` 或提交编号调用 `diag_*`、`lint*` 与 `profile_analyze` | 新增专用 MCP 工具名：违反工具面 22 项收敛原则 |
| 将 `forced`/`on_demand` 与大文件引导统一收口在 `internal/harness` 渲染器 | 消除 `cmd_campaign_run.go` 对模板字面量的脆弱 `strings.Replace` 及跨四处重复描述 | 保留多处副本手工同步：任一处改文案即静默失配 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0–L1 记忆原语、工具契约与提示真源 | P2 L3 search 产物解析、去陷阱与动态提示 | P3 L3 MCP 全工具链贯通与合并 | P4 L4 CLI/启动器结构收敛与门禁升级 |
|---|---|---|---|---|
| 1 L0–L1 原语与提示真源 | X | | | |
| 2 L3 search 解析与动态提示 | X | X | | |
| 3 L3 MCP 全工具链贯通 | X | X | X | |
| 4 L4 结构收敛与门禁验证 | X | X | X | X |

## 验收标准

1. 当以真实 CLI/MCP 子进程启动专注模式（`--tools campaign --no-finish`）服务并在无原始 `stderr` 的战役中调用 `read_hashlines`、`lint`、`lint_and_check_patch`、`diag_compiler`、`diag_ptxas`、`diag_resource_diff`、`diag_ir` 及 `profile_analyze` 时，19 项战役工具全部可达且支持 `"root"`/`"best"`/提交编号引用与活跃父代默认回退。验证：`go test -timeout 120s ./internal/tools/... ./internal/mcp/... ./cmd/kernel-agent-rsi/...`。
2. 当运行 `internal/harness` 表面校验、多起点/分片前缀测试及超 `6 KiB` 大内核快照构建时，系统生成可改符号大纲并引导按区间读取，无跨包 `strings.Replace` 模板修补，且满足 `6144` B 上限与静态前缀命中率。验证：`go test -timeout 120s ./internal/harness/... ./cmd/kernel-agent-rsi/...`。
3. 当纯 PyTorch 基线候选产生 IR 退化、零溢出 `GAIN` 候选含可调旋钮或返回多例快检结果时，系统分别发出单目标 `diag_ir` 与水位节流 `campaign_sweep(mode="knobs")` 提示，且代理侧回执零 `.karsi/` `full_report_path` 暴露。验证：`go test -timeout 120s ./internal/search/...`。
4. 当执行子进程参数与文档/技能命令字符串反扫及真实 CLI/MCP 进程端到端检查时，`make test`、`make test-race`、`make check`、`wiring_audit.py`、`complexity_delta.py` 与 `dsm.py` 全部零错误通过。验证：全套门禁命令输出。

## 待决定

- 大内核快照切换阈值：对齐 `campaign_next` 既有 `6144` B 上限，超出时在快照内输出 `codeslice` 符号大纲与首尾预览（按默认值执行）。
