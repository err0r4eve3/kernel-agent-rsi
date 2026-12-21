# 吸收 R3–R5 前沿算子与弱模型 Agent 原语

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

R3–R5 三轮前沿蒸馏暴露 6 处未代码化短板：`crates/karsi-core` 缺异步拷贝无等待与共享内存写无同步规则；弱模型 `SEARCH/REPLACE` 依赖原文精确复述且耗费输出 token；`internal/store` 缺慢–快对照对、负向避坑边与防塌缩增量剧本；`internal/campaign` 缺归一化 SOL Score、自动寄生改动剥离与分形预算切分；`internal/evo` 缺代码新颖度拒采、行为维度 MAP-Elites、Entropic PUCT 与 Bandit；`internal/harness` 缺逐例 Pareto 筛选与声明式校验规则自演化门禁。

## 目标

1. 补齐 `KP16/KP17` 确定性并发安全静态规则（异步拷贝未配对等待、共享内存写后无同步）。
2. 提供 Hashline 行哈希锚定编辑协议并接入 `internal/tools` 统一工具面（`read_hashlines` + `lint_and_check_patch`）。
3. 扩展 SQLite `SCHEMA_VERSION=2` 承载慢–快对照对、经验图边、ACE 增量剧本及固定字节主动上下文装配。
4. 落地 SOL Score 归一化指标、自动 Optimization Dropout 剥离与分形父/子战役预算切分。
5. 落地代码新颖度拒采、硬件行为维度 MAP-Elites、逐 Case Pareto、无权重 Entropic PUCT 与 UCB1 Bandit。
6. 落地 GEPA 逐例 Pareto 候选筛选、CAKE 声明式规则双边回放门禁及 FlashMLA-ETAP/反作弊 KB。

## 非目标

- 修改并行代理在改的 `M` 状态文件（`cmd/kernel-agent-rsi/main.go`、`internal/search/*`、`internal/brief/brief.go` 等）。
- 引入 Python、CGO、外部 SMT 求解器（Z3/VerCors/Lean）或在线权重更新 RL 训练栈。
- 实施 `git commit` 或 `git push`（避免混入工作区并行未提交改动）。

## 约束与必须保持的契约

- 保持零 Python、`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`（读自 `CLAUDE.md`、`go.mod`）。
- 严格 L0→L4 下三角依赖，本轮仅改 L0/L1 包与 `kb/`，不改动 `cmd/`（读自 `CLAUDE.md`）。
- `KP01–KP15` 与既有 `store` v1 表完全向后兼容（读自 `crates/karsi-core/src/lint.rs`、`internal/store/schema.sql`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 纯 Rust 词法级 `KP16/KP17` | 10 ms 内反馈弱模型且无外部运行时 | 接入 Z3/VerCors：违背 `CGO_ENABLED=0` 与无 Docker |
| FNV-1a 2 字符无歧义 Hashline 锚点 | 消除弱模型复述负担并大声拒绝漂移 | 裸行号编辑：并发/漂移易静默写歪 |
| SQLite `CREATE TABLE IF NOT EXISTS` 升 v2 | 向后兼容 v1 库并保持严格事务与类型 | 新建独立 JSONL 文件：失事务一致性 |
| 词法 4-gram shingle 新颖度拒采 | 纯 Go 零向量库即可拦截近似重复候选 | 引入 embedding 模型：增加部署与慢推理成本 |

## 设计矩阵

| 目标 \ 设计参数 | P1 Rust 安全规则 | P2 Hashline 编辑面 | P3 经验图与 ACE 剧本 | P4 SOL/Dropout/预算 | P5 行为进化与 Bandit | P6 GEPA/规则门禁/KB |
|---|---|---|---|---|---|---|
| 1 并发安全规则 | X | | | | | |
| 2 Hashline 工具闭环 | X | X | | | | |
| 3 经验图与主动上下文 | | | X | | | |
| 4 SOL 与自动 Dropout | | X | | X | | |
| 5 新颖度与行为进化 | | | | | X | |
| 6 反思门禁与规则演化 | | | | | | X |

## 验收标准

1. 当源码含 `cp.async`/`memcpy_async` 无等待原语或含 `__shared__` 写入但全文件无同步原语时，`karsi-verify` 分别报告 `KP16` error 与 `KP17` warning（严格模式 error），正确配对样本 0 误报。验证：`cargo test --workspace`。
2. 当通过 `read_hashlines` 读得锚点后调用 `lint_and_check_patch(hashline_edits=...)` 时，合法锚点完成打补丁与 T0 lint，漂移哈希被大声拒绝并返回实际哈希与邻近行提示。验证：`go test -race ./internal/patch/... ./internal/tools/...`。
3. 当向 SQLite 写入慢–快对照对、经验边与重复/有害 ACE 剧本条目并调用 `AssembleActiveContext` 时，系统幂等去重、按净收益剪枝并严格遵守 `MaxBytes` 上限。验证：`go test -race ./internal/store/...`。
4. 当输入基线/候选/物理下界时 `ComputeSOLScore` 满足 `1.0/0.5/0.0` 锚点，注入寄生 edit hunk 被 `RunOptimizationDropout` 剥离，且 `AllocateChildBudgets` 总和守恒。验证：`go test -race ./internal/campaign/...`。
5. 当运行 `NoveltyGate`、`BehaviorGrid`、`ParetoFrontByCase`、`EntropicPUCTPolicy` 与 `EnsembleBandit` 时，近似重复代码被拒、行为桶保留各自最优且高 `beta` 偏向尾部突破。验证：`go test -race ./internal/evo/...`。
6. 当运行 `SelectParetoCandidates` 与 `ValidateAndPromoteRules` 时，非支配候选全部保留，误报合法样本或含非法正则的新规则被拒。验证：`go test -race ./internal/harness/...`。

## 待决定

- 无（用户已授权自行起草并实现）。
