# 六篇前沿经验吸收：Lint 硬门禁与 RSI 自演化闭环

状态：草案　日期：2026-12-22　时间预算：2 个会话

## 问题

精读 NVLabs KDA²、Meta KernelEvolve、Spheron、IJCAI-26 综述、Keyhole 白皮书与 Agent-Harness 指南并核对 `main 29a5ff8` 源码后，确认 5 处断链：`internal/harness/rule_miner.go` 产出的 `verifier_rules.json` 在 T0/`funnel`/`search`/`karsi-core` 中 0 生产调用且 `coreRuleIDRe` 只保护 `KP01–KP17`；`internal/adapter/gpu_exec_single.go` 默认固定 `seed=20260101` 且 `BenchGraphCmd` 无换输入重放校验；`internal/search/llm_usage.go` 仅记账无硬预算熔断；`internal/datarsi/ingest.go` 未覆盖 KDA² 五类作弊与跨卡退化；`internal/kb/kb.go` 缺健康度检查且 `EnforcerRegistry` 升级与过期退场未接 flywheel。

## 目标

1. 在 Rust `karsi-core` 新增 `KP27–KP31`（KDA² 作弊、非 CUDA 专属旋钮、提示注入）、`ML11` KB 健康检查与 `oracle.rs` 严格全元素/极值衰减校验模式。
2. 打通 `verifier_rules.json` 到 L1 `internal/funnel` T0 门禁、扩充 `internal/datarsi` 失败分类与 `coreRuleIDRe` 防遮蔽，并在 `internal/harness`/`internal/rsi` 落地过期退场审计、升级曝光与自主度回滚。
3. 在 L1 `internal/adapter` 补齐动态随机盐（禁复测复用旧 stamp）与 Graph Replay 计时后换输入校验契约。
4. 在 L3 `internal/search` 与 `internal/relay` 落地 4 态节点记忆算子、渐进单 shape 先攻编排、后端分叉调优空间、硬预算熔断（含 `TokensPerVerifiedGain`）与 `ReGraphT` 推理图卡片。
5. 完成 L4 CLI 接线、契约测试与全套五项仓内门禁，确保 0 死调用与全链路回归绿灯。

## 非目标

- 不引入 Python 控制面、CGO 或新的通用编码 Agent 框架（如 LangGraph/CrewAI）。
- 不改动 `internal/gateway` 思考方言或 `internal/scheduler` 多卡调度模型。
- 不放宽既有 `oracle.rs` 多尺度探针、`NaN` 投毒或 T2 ABBA/BAAB 配对门禁。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：`internal/proc`、`internal/store`、`internal/probe`、`internal/tools`、`internal/gateway`、`internal/scheduler`（读自 `CLAUDE.md` 与 `docs/arch-contract.json`）。
- 保持 `CGO_ENABLED=0` 与零 Python 控制面；SQLite 变更必须走 `internal/store/schema.sql` 幂等迁移。
- 保持既有 `OptimizeConfig`、CLI 子命令及 `karsi-ipc/v1` 请求字段向后兼容（读自 `internal/search/optimize_config.go`、`crates/karsi-core/src/ipc.rs`）。
- 交付前必须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`（含 `leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 动态规则经双面回放后直接接入 `funnel/stage_t0.go` | 闭合 `rule_miner.go` 死链且保留 Rust 内置规则不可遮蔽边界 | 只靠 Prompt 提醒或另起校验栈：无法确定性拦截且违反单一规范面 |
| `KP27`/`KP30`/`KP31` 设 `error`，`KP28`/`KP29` 初期设 `warning` | 兼顾硬防作弊与低误杀，待双面回放零误杀后升 `error` | 全部直接 `error`：魔数与窄精度启发式可能在合法 kernel 误拦 |
| 规则与 KB 过期采用可逆 `DEPRECATED` 退场提案 | 落实 Anthropic 退场提醒与 KDA² Wiki 裁剪且不丢证据链 | 直接物理删除：误删难回滚且破坏 L2 溯源 |
| 渐进单 shape 先攻做成显式开关 `--progressive-core` | 复刻 KDA² 1.85× vs 1.01× 解耦收益，同时不改既有默认路径 | 强制所有多 shape 任务改两阶段：影响小任务与既有对照基线 |

## 设计矩阵

| 目标 \ 设计参数 | P1 Rust Lint/Oracle | P2 L1 规则/RSI 闭环 | P3 L1 动态盐/Graph 校验 | P4 L3 搜索/预算/中继 | P5 L4 CLI 与门禁 |
|---|---|---|---|---|---|
| 1 静态规则与严格 Oracle | X | | | | |
| 2 动态规则接线与退场 RSI | X | X | | | |
| 3 动态随机盐与 Graph 校验 | X | | X | | |
| 4 记忆算子/渐进/熔断/推理图 | | X | X | X | |
| 5 CLI 接线与五项门禁 | X | X | X | X | X |

## 验收标准

1. 当输入含硬编码边界、魔数归一化/截断、低精度衰减 LUT、非 CUDA 专属旋钮、提示注入、问题 KB 卡片或局部超差输出时，系统命中 `KP27–KP31`/`ML11` 并按严格全元素上限拒收。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml`。
2. 当从失败聚类挖掘 `ER-*` 规则并运行 flywheel 后，系统禁止遮蔽 `KP01–KP99`、将晋升规则在 `funnel` T0 真实拦截、标出 0 命中过期规则与 `TierProse` 待升级项，并在事故后回滚自主度阶段。验证：`go test -race ./internal/datarsi/... ./internal/harness/... ./internal/rsi/... ./internal/funnel/...`。
3. 当启用冠军复测或 `BenchGraphCmd` 换输入校验时，系统生成新随机盐并绕开旧 stamp、在计时后换新输入重放核对输出，并区分 `eager` 与 `graph_replay` 口径。验证：`go test -race ./internal/adapter/...`。
4. 当启用 4 态记忆算子、`--progressive-core`、后端分叉调优模板、硬预算上限或 `ReGraphT` 中继卡片时，系统正确切换上下文算子与阶段、超预算即优雅收尾输出 `TokensPerVerifiedGain` 并校验推理图字段。验证：`go test -race ./internal/search/... ./internal/relay/...`。
5. 当执行 CLI 新增检查与全套仓内门禁时，所有契约与回归测试零失败。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | Rust `karsi-core` `KP27–KP31`、`ML11`、`oracle.rs` 严格模式 | 1 |
| M2 | `verifier_rules.json` 接 T0、`datarsi` 分类扩容、退场审计与自主度回滚 | 2 |
| M3 | `internal/adapter` 动态随机盐与 Graph Replay 换输入校验 | 3 |
| M4 | `internal/search` 与 `internal/relay` 记忆算子/渐进/模板/硬熔断/`ReGraphT` | 4 |
| M5 | L4 CLI 接线、契约测试与五项门禁全绿 | 5 |

## 待决定

- 与 `wt-audit-r2` / `feat/agent-perf` 的实施顺序：默认等两分支合入 `main` 后再按 M1–M5 开工（避免 `lint.rs`/`oracle.rs`/`search/turn.go` 冲突）？
- `KP28`/`KP29` 初期严重级别：默认先设 `warning`，经双面零误杀回放后再升 `error`？
- `--progressive-core` 默认开关：默认仅在显式开启且 `len(Cases) >= 3` 时启用，保持既有默认行为不变？
- 确认后交付范围：按 M1–M5 一次完成实现、跑通 5 项门禁并提交推送 `origin/main`？
