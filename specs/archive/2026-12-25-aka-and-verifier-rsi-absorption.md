# 吸收 AKA 与 2026 前沿 Verifier/Harness RSI 门禁机制

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

对比阿里 AKA（`gpu-wiki` + `Evolver`）及 2026 前沿 RSI 文献（`arXiv:2610.11464`、`arXiv:2609.24972`），现有 `kernel-agent-rsi` 仍有四处可低成本加固的门禁缺口：`kb.SearchWithOptions` 缺少有界置信淡入正向提权、卡片类型先验与工具链漂移状态降权；`rsi.EvaluateCandidateCard` 未拦截 `unstable`/`unknown` 状态、基准题名硬编码及无物理归因的 `anti-strategy` 套话；`harness.ValidateAndPromoteRules` 缺少合法锚点防坍缩护栏、空泛正则拦截与冗余零边际召回规则裁剪；`harness.ValidateSurface` 与 `RunHarnessRSI` 缺少常驻协议层可移植性检查与多文件寄生改动的留一消融裁剪。

## 目标

1. 在 `L0 internal/kb` 实现 `wiki_score.py` 式有界置信淡入正向提权、卡片类型先验（含活动告警提权）与工具链漂移状态降权。
2. 在 `L1 internal/rsi` 实现 `wiki-gate` 式 `unstable`/`unknown` 拒收、基准题名匿名化守卫与 `anti-strategy` 既定事实四要素准入门。
3. 在 `L1 internal/harness` 规则门禁（`gepa.go`/`rule_miner.go`）实现合法锚点防坍缩护栏、空泛正则拒收与贪心边际召回冗余规则裁剪。
4. 在 `L1 internal/harness` 演进表面（`surface.go`/`rsi_loop.go`）实现常驻协议层可移植性边界检查与留一文件消融裁剪（RRSI pruner）。

## 非目标

- 不修改并行 worktree 正在编辑的 `internal/datarsi/{offline_factory,trajectory_audit*,schema}.go`、`internal/harness/{efficiency_gate,live_surface}.go`、`internal/search/*` 或 `cmd/kernel-agent-rsi/cmd_rsi.go`。
- 不新增导出符号（遵守 `C9` 零孤儿导出门禁）或引入新的外部控制面依赖。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：存储归属 `internal/store`，探针归属 `internal/probe`，子进程隔离归属 `internal/proc`，工具面归属 `internal/tools`，出站 LLM 网关归属 `internal/gateway`，跨进程排他调度锁归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面，且所有现有 `kb`、`rsi`、`harness`、`datarsi` 单元测试与 `make check`（`A1–A8`、`C1–C12`）全绿。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 正向反馈提权采用 `1 + 0.35*min(1,N/8)*net` 置信淡入 | 吸收 `wiki_score.py` 防马太效应，同时保留既有 `harmful` 非对称衰减与棘轮淘汰 | 无上限线性提权：单次偶然成功或高曝光旧卡会垄断召回 |
| `anti-strategy` 强制 `>=40` 字物理机制与反套话校验 | 吸收 `wiki-gate` 既定事实四要素，阻断“测了没收益”污染负向经验池 | 允许裸结果入库：会误导弱模型过早放弃高上限优化方向 |
| 规则门禁强制 `>=1` 合法锚点与贪心边际召回裁剪 | 吸收 `arXiv:2610.11464`，防止自演进检测器坍缩为全拒收或夹带死规则 | 仅看 bad 命中总数：全拒收正则或搭便车零命中规则会蒙混过关 |
| 可移植性检查仅作用于 `AlwaysOn` 与 `skills/*/SKILL.md` | 对齐 AKA `Evolver` 原则，同时允许 `kb/` 存放带前提的微架构参考卡 | 全局禁止微架构助记符：会误杀合法的 `kb/` 硬件陷阱卡 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/kb` 置信淡入与类型先验 | P2 `internal/rsi` 既定事实与题名匿名守卫 | P3 `internal/harness` 锚点护栏与规则裁剪 | P4 `internal/harness` 可移植性与留一消融 |
|---|---|---|---|---|
| 1 知识召回置信淡入与漂移降权 | X | | | |
| 2 负向经验准入与题名匿名守卫 | | X | | |
| 3 检测器防坍缩与边际召回裁剪 | | | X | |
| 4 协议可移植性与寄生改动裁剪 | | X | X | X |

## 验收标准

1. 当卡片 `Helpful > Harmful` 时，提权按 `total/8` 线性淡入且上限 `<=1.35x`；`technique-card`/`anti-strategy` 同分高于 `doc`，漂移状态卡片乘 `0.80`。验证：`go test ./internal/kb/...`。
2. 当候选卡为 `unstable`/`unknown`、含硬编码基准题名、或 `anti-strategy` 缺 `>=40` 字物理机制/写 `"on this operator"` 时，`EvaluateCandidateCard` 返回 `reject`。验证：`go test ./internal/rsi/... ./internal/datarsi/...`。
3. 当 `replaySuite` 含 0 条合法锚点、规则为空泛正则 `.*`、或夹带零边际召回规则时，`ValidateAndPromoteRules` 分别拒收前两者并将冗余规则写入 `PrunedRuleIDs`。验证：`go test ./internal/harness/...`。
4. 当 `AlwaysOn`/`SKILL.md` 含基准题名或芯片锁定汇编时，`ValidateSurface` 拦截（`kb/` 不受限）；当胜出多文件候选含无边际收益寄生改动时，`RunHarnessRSI` 自动剥离并写入 `PrunedPaths`。验证：`go test ./internal/harness/... && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 撰写对比与调研报告并落地 P1 `internal/kb` | 1 |
| M2 | 落地 P2 `internal/rsi` 既定事实四要素与题名匿名化 | 2 |
| M3 | 落地 P3 `internal/harness` 锚点护栏与贪心边际召回裁剪 | 3 |
| M4 | 落地 P4 `internal/harness` 可移植性检查与留一消融裁剪，全量门禁、归档并推送 `origin/main` | 1–4 |

## 待决定

- 无（按默认值执行）。
