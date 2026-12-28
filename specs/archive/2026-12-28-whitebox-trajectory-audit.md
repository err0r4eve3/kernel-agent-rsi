# 白盒因果轨迹审计与方法论剖析

状态：已交付　日期：2026-12-28　时间预算：1 个会话

## 问题

现有 `rsi audit`（`internal/datarsi/trajectory_audit_render.go`）只输出整场漏斗、预算曲线和异常动作表，未展示逐步因果 DAG、`campaign_sources` 代码拓扑差分、`n_regs`/`n_spills` 物理悬崖、`injected_context_json` 知识归因与截止线 `void` 截断快核现象。导致 `ab3` 与 `ab3-merged`（`mla_paged_decode` `n=12`）呈现 `35–44x` 对 `96–131x` 双峰时难以从审计输出直接定位根因。

## 目标

1. 在 `internal/datarsi` 实现逐步白盒因果提取器，读取 `campaign_submissions` 与 `campaign_sources`，输出拓扑指纹、结构差分、关键行 diff、物理区态与因果角色。
2. 在 `internal/datarsi` 汇总跨实验及单场的注入上下文（`kb:*`/`kb_idx:*`/`pb-*`/`hw_get:*`）因果归因，并识别截止线截断快核与反应式消溢检索漂移。
3. 复用现有 `rsi audit --format` 扩展 `html` 值域（不新增子命令或 flag），在 Markdown 与单文件交互 HTML 中同步渲染白盒视图。
4. 拉取 12 场 `mla_paged_decode` 实测账本生成解剖报告与交互页，并将白盒方法论与双峰物理相图沉淀至 `docs/rsi-experiment-methodology.md`。

## 非目标

- 不新增 CLI 子命令或可选 flag（遵守 `cli_contract_test.go` 与 CLI 表面收敛规则）。
- 不修改 SQLite schema 版本、`campaign_submissions` 写入逻辑、搜索决策或历史旧账本。
- 不改动官方适配器口径或 `kb/` 卡片内容。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：`internal/store`（L0）→ `internal/datarsi`（L1）→ `cmd/kernel-agent-rsi`（L4）。
- 严格通过 `store.OpenReadOnly` 只读审计，历史账本字节哈希零变化。
- 所有新增导出符号与结构体字段从 `cmd/*/main()` 可达且带 JSON tag（过 `C9`、`C12`、`C13`）。
- 保留 `RenderTrajectoryAuditMarkdown` 既有 `## 1.`、`## 1b.`、`## 2.` 与摩擦表输出契约。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `rsi audit` 上扩展 `--format html` 与 `WhiteBox` 字段 | 复用主审计入口，保持 CLI 子命令与 flag 数零增长 | 新建 `rsi whitebox` 子命令：违反 CLI 表面收敛约束 |
| 从 `campaign_sources` 正则提取确定性结构指纹 | 离线零依赖 Python/外部模型即可对全量历史库稳定重放（不触碰 `internal/gateway`） | 调外部推理接口总结轨迹：引入不可复现成本与幻觉风险 |
| 单文件交互 HTML 内嵌 JSON（`</` 转义） | 符合灰阶+单强调色工作台规范，双击或本地服务即用 | 拆多文件前端工程：增加构建与交付复杂度 |

## 设计矩阵

| 目标 \ 设计参数 | P1 结构指纹与单步因果提取 | P2 注入归因与异常动作 | P3 MD/HTML 渲染与 `--format html` | P4 12 场解剖与方法论文档 |
|---|---|---|---|---|
| 1 逐步白盒因果提取 | X | | | |
| 2 注入归因与拦截信号 | X | X | | |
| 3 零新增 CLI 渲染视图 | X | X | X | |
| 4 实测解剖与方法论 | X | X | X | X |

## 验收标准

1. 当 `AuditLedgerPaths` 只读打开含 `campaign_sources`、`n_spills`、`injected_context_json` 与 `void` 截断的账本时，系统输出正确拓扑、负向 `delta_spills`、`causal_role`、`deadline-void-score-cutoff` 动作与 `injected_attribution`，且 DB 文件 SHA-256 不变。验证：`internal/datarsi/trajectory_audit_test.go`。
2. 当执行 `rsi audit --db <dir> --format json|md|html` 时，系统均返回 0 退出码；Markdown 包含 `## 3.`/`## 4.`，HTML 内嵌完整 JSON 且不含未转义 `</script>`。验证：单测与真实 12 场账本实跑。
3. 当对生成的 `explorer.html` 运行 `ui_lint.py` 与 `ui_render_check.mjs` 时，无 E 级错误。验证：两条机检命令输出。
4. 当对 `scratch/2026-12-28-whitebox-autopsy/report.md` 运行 `research-report-audit.py` 时，审计通过且 `docs/rsi-experiment-methodology.md` 覆盖五段因果闭环、二维物理相图与三类黑盒混杂因子。验证：脚本退出码与 `make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 规格定稿与 `internal/datarsi/trajectory_whitebox.go` 接通 | 1 |
| M2 | `trajectory_audit_render.go`、`cmd_rsi.go` `--format html` 与单测 | 1、2 |
| M3 | 拉取 12 场 `winHome` 账本生成交互页、解剖报告与机检 | 2、3、4 |
| M4 | 更新方法论文档、独立规格审查、全量验证、归档与推送 | 1–4 |

## 待决定

- 无（用户已明确要求白盒化整个过程并剖析方法论）。
