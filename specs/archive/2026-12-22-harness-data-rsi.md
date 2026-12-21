# Harness / Data RSI 双闭环与飞轮底座

状态：已交付　日期：2026-12-22　时间预算：2 个会话

## 问题

当前仓库虽有 `internal/rsi`、`internal/harness/{surface,ppc,gepa}` 与扁平单轮 `memory/export_rlvr.go`，但两条闭环均未打通：Data 侧缺在线慢→快对照对/负向避坑边/ACE 增量剧本提炼，离线缺多轮修复链折扣 SOL 回报、模板去重与 GRPO 方差体检，也缺随 `oracle_version` 升级重判重筛的 A/B/C/D 数据集血缘；Harness 侧缺从重复失败簇自动挖掘声明式规则（CAKE）并过双边零误杀门禁，以及 GEPA 逐例 Pareto + `$HOME` 外 3-arm 沙盒进化闭环。

## 目标

1. 落地在线 Data RSI 提炼引擎：从 L2/真实战役轨迹幂等提炼慢→快对照对、负向避坑边与 ACE 增量剧本，并支持固定字节主动上下文装配。
2. 落地离线多轮链与重判 A/B/C/D 数据工厂：构建修复链与折扣 SOL 回报，执行模板去重/方差过滤/难度分桶，支持 `oracle_version` 升级非破坏性重判重筛。
3. 落地声明式规则挖掘与双边回放门禁：从重复失败簇生成 `verifier_rules.json` 候选规则，经合法样本零误杀与坏样本召回门禁后原子晋级且可回滚。
4. 落地 Harness 反思 Pareto 与 `$HOME` 外 3-arm 闭环：基于失败簇与慢→快对照对生成合规表面候选，在 `$HOME` 外沙盒执行 `no_harness/baseline/candidate` 对照与 GEPA 逐例筛选，支持回滚。
5. 落地飞轮联动 CLI（`cmd/karsi-rsi`）并完成真边界验收：串联 Data/Harness 双环，先过历史真实轨迹回放与仓库门禁，再做弱模型与 7900 XTX 同预算开关对照。

## 非目标

- 修改并行代理正在改动的在改文件（`M` 状态文件、`go.mod`、`internal/store/schema.sql`、`internal/harness/{surface,ppc,gepa}.go`、`cmd/kernel-agent-rsi/*`、`cmd/karsi-ctl/*`、`internal/search/*`）。
- 执行 `git commit` 或 `git push`（避免混入或依赖并行未追踪包导致远端构建断裂）。
- 引入 Python、CGO、外部 SMT 求解器或 GPU 后训练权重更新执行器。

## 约束与必须保持的契约

- 保持零 Python 与 `CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`（读自 `CLAUDE.md`、`go.mod`）。
- 严格 L0→L4 下三角依赖：`internal/datarsi`（L1）仅依赖 L0 包，`internal/harness`（L1/L2）不反向 import `cmd/`，`cmd/karsi-rsi`（L4）不直发 LLM HTTP（读自 `CLAUDE.md`）。
- `karsi-verify` 7 态判决核心与 `KP01–KP17` 规则不可被自演化规则禁用或覆盖；新表以幂等 `CREATE TABLE IF NOT EXISTS ... STRICT` 追加，不改 `internal/store/schema.sql`。
- 兼容 `memory.RegradeArtifact` 与现有 `optimize-summary.json` 结构（读自 `internal/memory/regrade.go`、`scratch/2026-12-22-real-data/optimize-summary.json`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 独立新包 `internal/datarsi` + 扩展 `internal/harness` | 与并行代理改动零文件冲突，增量可单独测试与验收 | 直接改 `internal/search/` 或 `internal/store/schema.sql`：冲突风险高 |
| `EnsureSchema` 幂等建 3 张 `STRICT` 表 | 复用单写者 SQLite 与事务一致性，不触碰 `schema.sql` | 散落 JSONL 文件：多表血缘与并发查询难维护 |
| 双受控表面（声明式规则 + `SurfaceSpec`） | 兼顾零误杀安全防线与弱模型技能/知识进化，隔离裁判核 | 允许直接改写 Go/Rust 验证器代码：易破坏防作弊不变量 |
| 真实历史回放 + 弱模型/7900 XTX 开关对照 | 在真实数据与真机边界验证闭环增益与代价 | 仅以 mock 单测宣称完成：违背真边界门禁 |

## 设计矩阵

| 目标 \ 设计参数 | P1 在线 Data 提炼 | P2 离线 A/B/C/D 工厂 | P3 规则挖掘与门禁 | P4 反思 Pareto 3-Arm | P5 飞轮 CLI 与验收 |
|---|---|---|---|---|---|
| 1 在线 Data 提炼 | X | | | | |
| 2 离线多轮链与重判 | X | X | | | |
| 3 声明式规则自演化 | X | | X | | |
| 4 Harness 3-Arm 闭环 | X | | X | X | |
| 5 飞轮联动与真边界验收 | X | X | X | X | X |

## 验收标准

1. 当导入 L2 记忆库或真实 `optimize-summary.json` 并执行 `CurateOnline` 两次时，系统幂等产出慢→快对照对、负向避坑边与 ACE 增量剧本且无重复行，`AssembleWeakModelContext` 严格不超过 `MaxBytes`。验证：`go test -race ./internal/datarsi/... -run TestOnline`。
2. 当执行 `AuditDatasetQuality` 与 `RegradeAndRebuild`（把作弊 `GAIN` 翻转为 `CHECK_MEASUREMENT`）时，系统保留原始判决、更新折扣 SOL 回报、剔除模板重复与零方差组，并生成链式 `A_raw/B_regraded/C_resampled/D_rewritten` 四份清单及 SHA-256。验证：`go test -race ./internal/datarsi/... -run TestOffline`。
3. 当从重复失败簇运行 `EvolveVerifierRules` 时，系统拦截含非法正则/作弊标记/对合法内核误报的候选规则，仅晋级零误杀且提升召回的规则，且 `RollbackVerifierRules` 精确恢复旧字节。验证：`go test -race ./internal/harness/... -run TestRuleEvolution`。
4. 当运行 `RunHarnessRSI` 时，沙盒严格位于 `$HOME` 外，拦截超配额/越界/grader 泄漏表面与基线退化，用 `no_harness` 对照排查平凡任务，经 GEPA 逐例 Pareto 晋级并写入 `harness_versions`/`experience_entries`，且 `RollbackHarness` 可精确还原。验证：`go test -race ./internal/harness/... -run TestHarnessRSI`。
5. 当运行 `karsi-rsi flywheel` 回放真实历史轨迹并执行 Layer 1（`make test`、`make test-race`、`make check`、`real_boundary_audit.sh`）及 Layer 2 弱模型/7900 XTX 开关对照时，产出完整报告与四臂数据集且零新引入失败。验证：`./bin/karsi-rsi flywheel` 及 `scratch/2026-12-22-harness-data-rsi/report.md`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `internal/datarsi`（schema、ingest、online curate、offline factory、单测） | 1–2 |
| M2 | `internal/harness/{rule_miner,rsi_loop,flywheel,rsi_loop_test}.go` | 3–4 |
| M3 | `cmd/karsi-rsi` CLI、Layer 1 门禁、Layer 2 弱模型与 7900 XTX 实测报告 | 5 |

## 待决定

- 无（用户已通过 4 项决策确认全部边界）。
