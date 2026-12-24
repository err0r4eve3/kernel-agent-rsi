# 跨层集成缺口全量收口与正向防断链机械门禁

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 1.5–2.5 小时）

## 问题

`L0→L4` 架构切换至外部代理 `CampaignService` 后，现役门禁只拦反向导入，漏掉五类正向断链：`karsi-rsi` 飞轮不读 `campaign_submissions`/`campaign_frictions`；`evolve-harness` 仍用硬编码 2 行玩具树和子串自证桩；`schema.sql` 残留 4 张零读写死表、3 张只写零读表及 56 个零生产调用导出函数；`evalQuick`/`evalAblation`/`Sweep` 旁路 `internal/scheduler` 且 `Scheduler.Pool` 字段悬空；缺少机械门禁阻止同类孤儿代码与表断链复发。

## 目标

1. `internal/store` 删除 4 张零读写死表（`hypotheses`/`candidates`/`measurements`/`decisions`）及孤儿方法，打通 `reviews`、`harness_versions`、`datarsi_dataset_manifests` 读链路，并让 `kb.Load` 支持架构族别名匹配且清零全仓 `internal/*` 零生产调用导出函数。
2. `internal/datarsi` 与 `internal/harness` 新增 `IngestCampaignLedger`（VaG 仅放行 `CONFIRMED` 正向增益并合并 `trace_verified` 摩擦），接入 `karsi-rsi ingest|flywheel`，并将 `evolve-harness` 玩具桩替换为基于 SQLite 真实慢→快对与失败簇的内容检索评测。
3. `internal/scheduler` 移除悬空 `Pool` 字段并将 `evalQuick`/`evalAblation`/`Sweep` 统一经 `internal/scheduler` 准入落库，`CampaignSubmitArgs` 支持 `evidence_refs` 引文归因，`karsi-ctl watch` 兼容读取 `campaign_submissions`。
4. `docs/arch-contract.json`、`scripts/arch_lint.sh`（`A8`）与 `scripts/real_boundary_audit.sh`（`C8–C11` + `--selftest`）落地冻结包隔离、SQLite 表读写闭环、零孤儿导出、MCP `<hint>` 工具可达与防退化桩机械门禁，并同步 `internal/rsi` `DefaultEnforcers()`。

## 非目标

- 删除已冻结但待强模型对照裁决的 `internal/orchestrate` 或 `internal/relay` 包。
- 新增 `internal/gateway` 出站 HTTP 端点或改动 `internal/proc` 进程组强杀原语。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：表清理与 Schema 10 升级收口在 `internal/store`（保持 Schema 5–9 封存账本 `OpenReadOnly` 只读兼容）；探针走 `internal/probe`；GPU 评测准入与收据走 `internal/scheduler`；工具定义走 `internal/tools`；子进程走 `internal/proc`；不新增 `internal/gateway` 出站调用。
- 全部新门禁必须在 `--selftest` 的真实历史错误样例上失败，并在现役代码库上 `make test`、`make test-race`、`make check` 零误报通过。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 删 4 张零读写死表与重复孤儿导出，打通 3 张只写表的 CLI 查询/审计读端 | 消除多套残缺代码误导后续 agent 抄错模板，满足每张表读写闭环 | 保留死表仅加注释：agent 仍会抄死方法，无法开启表读写零孤儿硬门禁 |
| `IngestCampaignLedger` 仅把 `CONFIRMED` 战役正向步标为可蒸馏，未确认正向步打 `mask_sample` | 阻断未过鲜种复测的噪声增益污染 `kb/curated` 与 RLVR 训练臂（VaG） | 全量摄入未确认 `score` 增益：会把 `NOT_CONFIRMED` 过拟合核混入知识卡片 |
| 在 `arch_lint.sh`/`real_boundary_audit.sh` 增加 `A8` 与 `C8–C11` AST/SQL 全量门禁 | 文字规范挡不住新增孤儿函数与表断链，必须靠 `make check` 与 CI 强拦截 | 维持 `C3` 手工列 10 个函数名：白名单外的 56 个孤儿导出全部漏检 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/store` + `internal/kb` + 各层孤儿导出清理与只写表读端闭环 | P2 `internal/datarsi` + `internal/harness` + `cmd/karsi-rsi` 战役账本飞轮与真实沙盒评测 | P3 `internal/scheduler` + `internal/tools` + `internal/search` + `cmd/karsi-ctl` 调度准入与归因统一 | P4 `docs/arch-contract.json` + `scripts/` + `internal/rsi` `A8`/`C8–C11` 机械门禁与 `--selftest` |
|---|---|---|---|---|
| 1 死表/孤儿清理、只写表闭环与 KB 架构族匹配 | X | | | |
| 2 战役账本飞轮摄入与去玩具桩沙盒评测 | X | X | | |
| 3 统一调度准入、`evidence_refs` 归因与 `watch` 兼容 | X | | X | |
| 4 冻结包隔离与正向防断链机械门禁（不再犯） | X | X | X | X |

## 验收标准

1. 当查询 SQLite Schema 10、运行 `karsi-ctl review list` / `karsi-rsi audit` / `karsi-rsi rollback` 及 `kb_search(arch="rocm")` 时，4 张死表已移除、旧 Schema 5–9 账本仍可只读审计、3 张原只写表均有生产读路径，且 `gfx1100` JSON 卡片被正确召回。验证：`go test ./internal/store/... ./internal/kb/... ./cmd/karsi-ctl/... ./cmd/karsi-rsi/...`。
2. 当对含 `CONFIRMED` 与 `NOT_CONFIRMED` 战役的 `campaigns.db` 运行 `karsi-rsi ingest` / `flywheel` / `evolve-harness` 时，系统直接摄入 `campaign_submissions` 与 `trace_verified` 摩擦（未确认正向步自动 `mask_sample=true`），且空内容文件名无法通过沙盒评测。验证：`go test ./internal/datarsi/... ./internal/harness/... ./cmd/karsi-rsi/...`。
3. 当执行 `campaign_submit`（`quick`/`ablate`/`evidence_refs`）与 `campaign_sweep` 及 `karsi-ctl watch --db` 时，GPU 路径统一写入 `scheduler_jobs`（`Scheduler` 无悬空 `Pool` 字段），显式引用 `pb-*` 触发引文归因，且 `watch` 渲染真实 `campaign_submissions` 摘要。验证：`go test ./internal/scheduler/... ./internal/search/... ./cmd/karsi-ctl/...`。
4. 当运行 `./scripts/arch_lint.sh --selftest`、`./scripts/real_boundary_audit.sh --selftest` 与 `make check` 时，`A8`（越界导入冻结包）和 `C8–C11`（死表/只写表、零调用导出函数、`<hint>` 未放行工具、玩具桩与 `EXACT_SHAPE_ROUTE` 回潮）在历史坏样例上全部报错失败，在现役仓库上 0 失败 0 警告。验证：`make check && make test && make test-race`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：Schema 10 删 4 张死表、闭合 3 张只写表读端、修 `kb` 架构族匹配、清零全仓 56 个孤儿导出符号 | 1 |
| M2 | P2：`datarsi.IngestCampaignLedger` + `karsi-rsi ingest/flywheel` 接入 + `evolve-harness` 真实内容检索评测替换玩具桩 | 2 |
| M3 | P3：移除 `Scheduler.Pool` 死字段、`quick`/`ablate`/`sweep` 接入 `scheduler`、`CampaignSubmitArgs.evidence_refs` 与 `karsi-ctl watch` 收口 | 3 |
| M4 | P4：`arch-contract.json` 冻结包声明、`arch_lint.sh` `A8` + `real_boundary_audit.sh` `C8–C11`（含 Go AST 零孤儿检查与 `--selftest`）+ `DefaultEnforcers()` 更新 | 4 |

## 待决定

- 已定（按默认值执行）：死表直接从新库 `schema.sql` 移除（升 `SchemaVersion = 10`），对存量旧库保持非破坏只读/向后兼容。
