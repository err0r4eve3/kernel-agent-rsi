# 跨栈能力对齐、评测供应链硬化与运维治理全量收口

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5–2.5 小时）

## 问题

实验-迭代微循环闭环后，底座仍存六处结构短板：`CampaignService` 硬关 `ddmin` 且仅支持 `.py` 路由合成、缺少 MACA 硬件模板且 `fix/c600-field-diagnostics` 未合流；两套 Python 评测器 4,350 行防作弊逻辑重复、CI 零单测且离线包混入 `.pyc`；`inspectOnce` 旁路调度器、`karsi-relay` 不读战役库；四套记忆缺少跨机脱敏同步包；CLI 缺 `doctor`/`init`/`gc`；`evolve-harness` 缺真实对抗内核拦截率门禁且 `lint.rs`（4,119 行）与 `campaign_service.go`（1,664 行）单文件膨胀。

## 目标

1. 拆分 `crates/karsi-core/src/lint.rs` 为职责子模块，补齐 `hardware/profiles/metax-maca-xcore1500.json`，并在 `internal/store` 与 `internal/memory` 提供遥测裁剪 `VACUUM` 及跨机脱敏经验包导出/导入。
2. 抽离共享 Python 评测防作弊核 `examples/_shared/karsi_py_eval.py` 并纳入 CI 与 `Makefile`，对齐 `examples/cuda_adapter` 与 `examples/maca_adapter` 批量参考及重放契约，净化打包脚本 `.pyc`，并在 `internal/harness` 增加真实正负内核语料拦截率/零误杀评测门禁。
3. 合入 C600 现场诊断硬化，拆分 `campaign_service.go`，将 `inspectOnce` 收口至 `internal/scheduler`，为 `CampaignService` 接通 C/CUDA/MACA 静态路由合成、可配置 `ddmin` 二分故障隔离与收官 `Dream` 暂存，并让 `internal/relay` 支持战役账本摘要与同步。
4. 在 `cmd/kernel-agent-rsi` 与 `cmd/karsi-ctl` 交付 `doctor`（经 `internal/probe` 与 `internal/proc` 体检）、`init`（多后端脚手架并过 T0 lint）、`memory export-bundle|import-bundle` 与 `karsi-ctl gc`，通过全量架构与真边界门禁。

## 非目标

- 在强模型内层对照完成前删除已冻结的 `internal/orchestrate` 或 `internal/relay` 包。
- 修改 `internal/gateway` 出站 HTTP 协议或新增 SQLite 物理表。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：环境与设备探测走 `internal/probe`；一次性子进程隔离走 `internal/proc`；SQLite 清理与读写走 `internal/store`；GPU 评测与探查准入走 `internal/scheduler`；工具定义走 `internal/tools`；不触碰 `internal/gateway` 出站边界，保持 `A8` 冻结包导入隔离与 `C8–C11` 零孤儿导出契约。
- 所有离线发布包与硬件模板必须 0 命中 `leak-check`，且不硬编码任何未公开保密硬件常数。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 抽离 `examples/_shared/karsi_py_eval.py` 并把无 GPU 单测跑进 CI 与 `make check` | 消除两套 Python 评测器双份改码漏同步，同时守住控制面零 Python 边界 | 把 Python 评测塞进控制面：违反零 Python 架构契约 |
| 用跨机脱敏经验包汇总有效 L2 轨迹与 SQLite 经验表，不新增第 5 套存储 | 在兼容现有 Schema 10 账本下打通多机经验回流并统一脱敏边界 | 新建独立同步库：加剧存储分裂并破坏 `C8` 表闭环 |
| `evolve-harness` 接入真实正负内核语料跑 Rust T0 + 演化规则实测 recall/precision | 阻断靠关键词子串自证晋级的无效规则，确保合法核零误杀 | 仅靠 `RequiredTokens` 字符串匹配：无法验证真实拦截力 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `crates/karsi-core` + `hardware/` + `internal/store` + `internal/memory` 模块拆分、GC 与经验包 | P2 `examples/` + `scripts/` + `.github/` + `internal/harness` 评测共享核、打包净化与真语料门禁 | P3 `internal/scheduler` + `internal/search` + `internal/relay` C600 合流、原生路由/ddmin 与战役中继 | P4 `cmd/kernel-agent-rsi` + `cmd/karsi-ctl` + `cmd/karsi-rsi` `doctor`/`init`/`gc` 与全门禁 |
|---|---|---|---|---|
| 1 L0 模块拆分、MACA 模板、存储 GC 与跨机经验包 | X | | | |
| 2 评测共享核 CI 纳管、打包去 `.pyc` 与 RSI 真语料门禁 | X | X | | |
| 3 C600 合流、战役原生路由/ddmin、统一调度与中继对接 | X | X | X | |
| 4 `doctor`/`init`/`gc`/经验包 CLI 交付与全门禁通过 | X | X | X | X |

## 验收标准

1. 当拆分 `lint.rs` 后运行 `hw list`、跨机经验包读写及存储 GC 时，`metax-maca-xcore1500` 被识别、敏感路径被脱敏且过期遥测被裁剪回收。验证：`cargo test --workspace && go test ./internal/store/... ./internal/memory/...`。
2. 当运行 Python 共享评测核测试、`package_release.sh --verify` 与 `internal/harness` 真语料门禁时，对抗样本被拦截、合法核零误杀且离线 tarball 含 0 个 `.pyc` 文件。验证：`python3 -m unittest discover -s examples/_shared -p 'test_*.py' && ./scripts/package_release.sh --verify && go test ./internal/harness/...`。
3. 当在 `CampaignService` 运行 C/CUDA 多专家 `sweep`、多 hunk 错误提交及 `karsi-relay digest/sync` 时，系统合成 T0 合规 C 路由、输出 `fault isolation` 诊断、`inspectOnce` 落库 `scheduler_jobs`，且中继直接消费战役结果。验证：`go test ./internal/search/... ./internal/relay/... ./internal/profiler/... ./internal/funnel/...`。
4. 当执行 `kernel-agent-rsi doctor`、`kernel-agent-rsi init --backend cuda|maca|triton|c`、`memory export-bundle|import-bundle` 与 `karsi-ctl gc` 时，生成的脚手架当场通过 T0 lint，`gc` 清理非晋级临时制品，全仓门禁全绿。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：`lint.rs` 拆分子模块、`metax-maca-xcore1500.json`、`store.VacuumAndPruneTelemetry` 与 `memory` 跨机脱敏经验包 | 1 |
| M2 | P2：`examples/_shared/karsi_py_eval.py` 去重 + CI/Makefile 单测、CUDA/MACA 适配器对齐、`package_release.sh` 去 `.pyc`、`harness` 真语料门禁 | 2 |
| M3 | P3：合入 `fix/c600-field-diagnostics`、拆分 `campaign_service.go`、`inspectOnce` 进 `scheduler`、原生 C 路由合成 + `ddmin` + `relay` 对接战役结果 | 3 |
| M4 | P4：`doctor`、`init`、`memory export-bundle|import-bundle`、`karsi-ctl gc` CLI 与全套门禁验收 | 4 |

## 待决定

- 已定（按默认值执行）：在强模型对照未完成前保留 `internal/orchestrate` 与 `internal/relay` 冻结边界，先打通 `karsi-relay` 对现役战役账本与 `report.json` 的脱敏摘要支持。
