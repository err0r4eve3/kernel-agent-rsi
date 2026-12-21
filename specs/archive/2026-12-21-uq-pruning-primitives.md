# 通用 UQ 剪枝、早停与预算路由原语规格

状态：已交付　日期：2026-12-21　时间预算：1 个会话

## 问题

`kernel-opt-harness` 当前覆盖查重、静态预检、隔离配对评测、变异正确性门与冻结交付，但缺少“预检之后、上 GPU 之前”的通用预算剪枝与多形状早停层，也缺少按有限测量预算拟合形状分派表的路由器。需要将成熟的通用统计与工程原语抽象并入核心包，同时严格保持零第三方依赖与双盲隔离边界。

## 目标

1. 新增纯 Python 标准库模块 `kernel_opt/pruning.py`，提供反馈隔离精英池（`EliteArchiveContext`）、保形风险控制校准器（`ConformalRiskCalibrator`）、任意时刻有效的分式 Kelly 投注 E-Process 监控器（`BettingEProcessMonitor`）以及配对多形状早停器（`ShapeEarlyStopper` 与 `calibrate_shape_stopper`）。
2. 新增纯 Python 标准库模块 `kernel_opt/routing.py`，提供预算约束下的形状分派路由器（`ShapeRouter` 与 `fit_router`）。
3. 扩展 `__init__.py`、`cli.py`（新增 `calibrate-crc`、`monitor-loss`）、零 GPU 演示第 5 节与中英双语文档/技能说明。
4. 通过全量单元测试、双盲/隐私词表全仓防泄漏扫描与独立对照审查后推送至 `origin/main`。

## 非目标

- 不引入任何未发表论文专属方法名、模型权重包、冻结树参数或未公开实验数据，保证严格的双盲与竞赛隔离。
- 不引入 `numpy`、`scipy`、`scikit-learn` 或任何第三方运行时依赖。
- 不修改任何其他本地项目目录。
- 不改变现有 7 态判决引擎与变异正确性门的既有语义。

## 约束与必须保持的契约

- 所有新增模块仅使用 Python >= 3.10 标准库，且不破坏已有 34 项测试。
- 统计原语仅采用公开教材与已发表文献术语（Conformal Risk Control, Angelopoulos et al., ICLR 2024；Betting E-Process, Waudby-Smith & Ramdas, JRSSB 2024）。
- 明确标注前提与边界（可交换性假设、有限样本冷启动下限 `m >= ceil(1/alpha) - 1`、以及 E-Process 噪声底线偏移）。
- `scripts/leak_check.py . --include-self --patterns-file`（配合仓库外本地临时词表）必须返回 0 命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 只合并通用标准库原语（方案 A） | 保持零依赖与低耦合，同时规避未发表成果的双盲与竞赛风险 | 直接合入完整研究代码与模型包：引入重依赖并破坏双盲隔离 |
| 用 `math.erfc` 与 `random.Random` 实现纯标准库统计原语 | 无需 `numpy`/`scipy` 即可在 CI 和无 GPU 环境跑通全部逻辑 | 依赖 `scipy.stats`：打破零依赖核心包契约 |
| 保留 `ConformalRiskCalibrator` 与 `BettingEProcessMonitor` 的 JSON 状态序列化 | 支持断点续传与跨会话校准状态持久化 | 仅内存状态：不利于长跑任务恢复 |

## 验收标准

1. 当运行 `python3 -m unittest discover -s tests -v` 时，系统通过全部既有及新增 UQ 剪枝/早停/路由/CLI 单元测试且零警告。验证：命令退出码为 0。
2. 当运行 `python3 examples/sparse_attention_demo/run_demo.py` 时，系统完整展示第 1–5 节（含冷启动 `m < 9` 锁定与解锁、E-Process 漂移报警、多形状早停与预算路由）。验证：命令退出码为 0 且输出含 `Section 5` 相关结果。
3. 当使用含原私有词表与禁公开术语表运行 `python3 scripts/leak_check.py . --include-self --patterns-file` 时，系统报告 0 命中。验证：命令退出码为 0。
4. 当完成独立对照审查、归档规格并推送 `main` 分支后，远端仓库包含全部新增模块与文档且测试状态干净。验证：`git status` 干净且 `git log -1` 与 `origin/main` 一致。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 实现 `kernel_opt/pruning.py`、`kernel_opt/routing.py` 并更新导出与 CLI | 1 |
| M2 | 扩展演示第 5 节、双语文档、`docs/uq-pruning.md` 与 `SKILL.md` | 2 |
| M3 | 新增单测、双盲防泄漏扫描、独立审查、归档规格并推送 GitHub | 1,2,3,4 |

## 待决定

- 无（已由用户确认采用方案 A）。
