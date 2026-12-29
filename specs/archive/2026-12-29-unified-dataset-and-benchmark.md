# 统一实验数据集与异构算子基准底座

状态：已交付　日期：2026-12-29　时间预算：2 个会话

## 问题

本机 `scratch/` 与 `.karsi/` 散落 78 个 SQLite 账本（去重 64 场战役、579 次提交，仅 15 场带库内源码）、18 个实验压缩包、75 个计时与 ABBA JSONL、49 个网关计费流水、159 个剖析与裁判 JSON 及 45 条知识库实证，另有远端主机未回传账本。格式异构、副本混杂、压测与真模型闭环未分表，导致白盒论文相图、基准回归与 RLVR 训练无法直接复用全量历史记录。

## 目标

1. 全量扫描并按内容哈希去重归集五类实验记录，零静默丢弃入库生成 `runs.jsonl`、`steps.jsonl`、`measurements.jsonl` 与对账清单 `CATALOG.json`。
2. 跨相邻目录与 `.tar/.tgz` 压缩包回填候选与基线源码至内容寻址仓 `blobs/`，并按 `T_full`、`T_metrics`、`T_partial` 标注完整度。
3. 按硬件族与脱敏规则物理拆出 `private` 与 `public` 双分区，并按五类工况（自主闭环、预写压测、人工调优、量尺校准、合成测试）打标隔离。
4. 基于统一数据底座导出并校验三轨基准（`Calib-Bench` 量尺防作弊集、`Campaign-Bench` 异构算子任务集、`Evol-Corpus` 确认态演化语料）。
5. 战役 `finish` 收尾时自动将完整源码快照与标准化记录增量写入本地数据集目录，杜绝后续实验漏存源码。

## 非目标

- 不改写或原地迁移 `scratch/` 下的原始历史账本文件，归集全程对源目录保持只读。
- 不在本任务中启动新的真机 GPU 算子评测或 RLVR 模型微调训练。
- 不将第三方对比论文仓库（`MAGOS`、`nemo-gym`、`RSI-Efficiency`）的外部样本混入自研实验主表（仅在 `CATALOG.json` 单独登记外部对照索引）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 分层：路径与 SQLite 只读兼容收口在 `internal/store`（保持 `SchemaVersion = 16` 不变），架构分类与脱敏路由复用 `internal/verify`（`ClassifyArch`、`CanonicalArchTag`），倍数换算复用 `internal/memory`（`SpeedupFromReductionPct`），原子写复用 `internal/proc`（`WriteFileAtomic`），网关日志解析对接 `internal/gateway` 审计格式，归集在 `internal/datarsi`，基准组装在 `internal/bench`，实时钩子在 `internal/search`。
- 新增或扩展的 CLI 子命令与参数须通过 `TestDocumentedCommandsExist`、`TestSubcommandsRefuseForeignFlags` 及文档命令字符串校验，不破坏现有命令契约。
- `public` 分区产物必须 100% 通过原生 `leak-check`（0 命中私有路径、密钥与受限硬件未公开参数）；`private` 分区留在 `.karsi/dataset/private/`（被 `.gitignore` 排除）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 采用 `runs` + `steps` + `measurements` + CAS `blobs` 四层结构 | 同时容纳多轮战役轨迹、单次 ABBA 与 7,200+ 行底层计时控制记录，零丢弃 | 硬塞进单一 `datarsi_trajectories` 表：无法表达冷热反转与剖析微基准记录 |
| 全量入库后按 `visibility` 与 `origin_regime` 分区视图过滤 | 既满足所有实验记录全部进数据集，又防止受限硬件外泄或压测数据污染 RLVR | 入库前丢弃残缺或内部记录：违背全量留档要求且丢失失败模式统计 |
| 纯 Go 流式直读 `.tar/.tar.gz/.tgz` 与历史 Schema 7–16 SQLite | 免解压落盘脏文件即可回填早期封存包内的账本与缺失源码 | Shell 调外部解压脚本写入临时目录：制造副本膨胀且跨平台易残留垃圾 |

## 设计矩阵

| 目标 \ 设计参数 | P1 四层模式与多源归集器 | P2 压缩包流式源码回填 | P3 双轨合规与工况分流 | P4 三轨基准构建导出 | P5 战役收尾自动入库 |
|---|---|---|---|---|---|
| 1 全量去重归集入库 | X | | | | |
| 2 源码回填与完整度定级 | X | X | | | |
| 3 合规分区与工况隔离 | X | | X | | |
| 4 三轨基准导出校验 | X | X | X | X | |
| 5 战役收尾实时封存 | X | X | X | | X |

## 验收标准

1. 当运行真实 CLI 进程归集本机全部实验目录时，系统只读扫描全部 SQLite、压缩包、JSONL 与实证 JSON，写入去重后的四层表且读回条数与 `CATALOG.json` 对账一致、`unparsed_errors` 为 0。验证：运行 `bin/kernel-agent-rsi` 归集命令并核对 `CATALOG.json` 与源文件清单。
2. 当归集含外部 `sources/` 或 `.tar.gz` 源码副本的历史战役时，系统按 SHA-256 回填 `blobs/` 并在 `steps.jsonl` 读回完整源码，带源码战役数显著高于库内原有的 15 场。验证：抽检回填后的 `source_sha256` 与 `blobs/` 字节哈希 100% 一致。
3. 当归集含 `c600`/`n260`/`local-hw` 及本机路径的记录时，系统将其路由至 `private` 分区，且对 `public` 分区运行 `bin/kernel-agent-rsi leak-check` 报 0 命中；查询 `Evol-Corpus` 视图时不命中任何 `prewritten_stress` 或 `synthetic_ci` 记录。验证：真实子进程执行 `leak-check` 与分区查询断言。
4. 当导出 `Calib-Bench`、`Campaign-Bench` 与 `Evol-Corpus` 时，系统生成带 SHA-256 清单与物理下界元数据的基准包，且基准自检与 `make check` 全绿。验证：运行 `make test`、`make test-race`、`make check` 与基准包校验子命令。
5. 当一场新战役执行 `campaign finish` 关闭时，系统自动把该战役及全部提交源码追加同步至 `.karsi/dataset/` 并可按 `campaign_id` 立即查到读回且加速比单位一致。验证：端到端战役关闭单测与 CLI 进程回归测试。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 四层 Schema、多源只读扫描器（SQLite/JSONL/JSON/Tar）与 CAS 源码回填 | 1、2 |
| M2 | `public`/`private` 合规分流、五类工况分类器与本机全量历史实验入库对账 | 1–3 |
| M3 | 三轨 Benchmark 构建器、战役 `finish` 自动入库钩子与全套门禁验收 | 4、5 |

## 待决定

- 远端未回传账本范围：已定：本机整理完成后，同步通过 SSH 只读拉取 `winHome`（`/root/karsi/`）与 `px-ts` 上尚未回传的账本增量并入同一数据集。
- 仓库内公开清单落点：已定：全量数据与源码 blob 存 `.karsi/dataset/`（不进 git），同时导出脱敏汇总索引 `docs/dataset-catalog.json` 纳入 git 跟踪。
