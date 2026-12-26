# 复盘沉淀分层化、Lint 化与规则化

状态：实现中　日期：2026-12-26　时间预算：1 个会话

## 问题

现有复盘链路虽已有 `audit-trajectory`、`lint memory` 与 `EvaluateCandidateCard`，但仍存在三处缺口：56 张存量 `kb/` 卡片缺少统一静态 Lint（26 张缺 `boundary`，11 张 `arch: []` 无显式 `portable_scope`）；复盘报告缺少防推销词、不利基线与跨战役复发滞留 `prose` 的机械校验；`SKILL.md` 混入特定芯片细节，`DefaultEnforcers()` 仍有 7 条非 `prose` 规则缺 `RegressionFixture`。

## 目标

1. 在 `L0` `crates/karsi-core` 新增 `lint kb`（`KL01–KL08`）与 `lint retro`（`RL01–RL07`）双域 Linter，双向对齐 Go `internal/verify` IPC 与 `internal/kb` 字段解析。
2. 规范化全部存量 `kb/curated/*.json` 与 `kb/*.md` 卡片并通过 `lint kb` 零错误零警告，剥离 `skills/kernel-agent-rsi/SKILL.md` 中的特定微架构细节。
3. 在 `L1` `internal/rsi`、`internal/datarsi` 与 `L3` `internal/search` 补齐执行者完整性校验、五层复盘沉淀路由管线（`guard > lint > gate > kb > prose`）、VaG 隔离与 `retro_state.json` 闭环读写。
4. 在 `L4` `cmd/kernel-agent-rsi` 扩展 `lint kb|retro` 与 `rsi retro`，在 `scripts/real_boundary_audit.sh` 新增 `C18`（含 `--selftest`）并通过全量门禁与真实报告回放验收。

## 非目标

- 不改动仓库外全局脚本 `~/Dev/Projects/claude-rsi/rsi.py`。
- 不新增 Python 控制面脚本（严格遵守 `Makefile` `check-py-scope`）。
- 不修改 `internal/store` SQLite 表结构，也不更改 `internal/kb` 既有跨架构召回排序行为。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：SQLite 持久化归属 `internal/store`，工具面归属 `internal/tools`，子进程隔离归属 `internal/proc`，静态校验与 IPC 归属 `crates/karsi-core` 与 `internal/verify`。
- 保持 `CGO_ENABLED=0` 静态构建、`A1–A8`、`C1–C17` 门禁、`TestEveryCLICommandAndSubcommandDocumentedInUsage` 与 `TestRepoKBCardsLoadAndSearch` 全部通过。
- `retro_state.json` 须在主战役闭环写入并在审计/读取侧消费，错误禁止丢弃，以保持 `C12`、`C13`、`C15` 闭合。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 Rust `karsi-core` 实现 `kb` 与 `retro` 双域 Linter | 复用既有 `secret_rules()`、降级正则与 `karsi-ipc/v1`，与 `kernel`/`memory`/`ledger` 单一真源一致 | 用 Python 脚本实现：违反 `Makefile` `check-py-scope` 零 Python 控制面红线 |
| `arch: []` 仅允许人工策展卡显式声明 `portable_scope: dsl_portable` | 区分有意跨架构通用算子律与单场蒸馏漏填架构，防止跨架构污染 | 全局允许空 `arch`：单架构结论可能被误用于异构芯片 |
| `C18` 校验 `kb/`、`SKILL.md` 与 `DefaultEnforcers()` 完整性 | 把沉淀规范从文字约定升为提交与 CI 硬门禁 | 仅写进 `docs/` 文档：历史已多次发生卡片漂移与规则缺夹具 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` `karsi-core` 双域 Linter 与 Go IPC/`kb` 对齐 | P2 `L0/L3` 存量 `kb/` 规范化与 `SKILL.md` 纯净化 | P3 `L1/L3` 五层复盘路由管线、VaG 与执行者棘轮 | P4 `L4` CLI、`C18` 门禁与全量验收 |
|---|---|---|---|---|
| 1 `kb`/`retro` 双域 Linter 与 IPC 对齐 | X | | | |
| 2 存量 `kb/` 合规化与 `SKILL.md` 隔离 | X | X | | |
| 3 五层复盘路由与执行者闭环 | X | X | X | |
| 4 CLI、`C18` 常驻门禁与验收 | X | X | X | X |

## 验收标准

1. 当对合法/非法 KB 卡片与复盘文档执行 `karsi-verify lint kb|retro` 及 Go `LintKB`/`LintRetro` 时，系统准确拦截 `KL01–KL08` 与 `RL01–RL07` 违规并放行合规样例，且 `karsi-verify selftest` 与 `C17` 双向对齐通过。验证：`cargo test --workspace && go test ./internal/verify/... ./internal/kb/...`。
2. 当对 `kb/` 全量卡片运行 `lint kb` 时，全部 56 张卡片零 Error 零 Warning，且 `SKILL.md` 不超过 `6144` 字节且无芯片/ISA 硬编码泄漏。验证：`./bin/kernel-agent-rsi lint kb kb/` 与 `go test ./internal/kb/...`。
3. 当运行 `datarsi.RunRetroPipeline` 处理混合 `CONFIRMED` 与 `NOT_CONFIRMED`/`VOID` 账本时，系统执行 VaG 隔离、将复发问题路由到五层、拦截无理由滞留 `prose` 的跨战役复发项，产出通过 `lint retro` 的 `karsi-retro/v1` JSON 与 Markdown，且 `runCloseEpochRSI` 写入 `retro_state.json` 并被审计读取。验证：`go test ./internal/rsi/... ./internal/datarsi/... ./internal/search/...`。
4. 当运行全量构建、测试、边界审计与三份历史真实复盘报告回放时，全部命令零失败通过且 `C18 --selftest` 拦截全部 3 类历史坏样例。验证：`make test && make test-race && make check && ./bin/kernel-agent-rsi rsi retro --db testdata --format md`。

## 待决定

- 无（按默认值执行）。
