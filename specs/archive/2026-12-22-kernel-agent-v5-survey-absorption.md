# Kernel Agent v5：调研高 ROI 机制吸收（Masked-UCB、IR 归因、防污染双价值记忆与沙箱加固）

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

基于 2026-12-22 跨平台 Kernel Agent 调研，当前 v4 存在 4 处低成本高回报缺口：Bandit 缺硬件饱和掩码且 `ProfileCmd` 未按 5D 行为聚类降频；`SlowFastPair` 写入未卡全 shape 单调性与 `E_lib`/`ρ` 双门限，检索未区分修错（Q1）与提速（Q2）且无连续失败降权；国产卡 profiler 计数器残缺时缺降低后 IR 静态归因；适配器缺候选先行、偏移分配、线程数守卫与 `>10×` 异常加速审计标记。

## 目标

1. 在 Rust `karsi-core` 补齐免计数器降低后 IR 静态归因（`diag ir`）、`>10×` 异常加速审计标记及块级 DSL 静态规则 `KP18–KP21`（`warp_size` 读自 `arch-spec`）。
2. 在 L0 `internal/store` 升级 SQLite `SchemaVersion = 4`，为 `slow_fast_pairs` 落地双门限防污染准入、硬件/波宽一票否决、Q1/Q2 双价值排序与连续 3 次失败自动降权。
3. 在 L1 `internal/adapter` 与 `internal/profiler` 补齐候选先行、偏移分配、经 `internal/probe` 的线程数守卫，以及 5D 静态特征 `K=3` 簇中心剖析抽样器。
4. 在 L3 `internal/search` 接入硬件饱和 Masked-UCB（`θ_sat=75%`）、5D 簇中心剖析门控、`diag ir` 证据注入及 Q1/Q2 防污染记忆闭环。
5. 在 L4 `cmd/kernel-agent-rsi` 暴露 `diag ir` 与离线 `memory rewind-import`（Optimization Rewind 逆向去优化导入），并通过全套 5 项架构与真边界门禁。

## 非目标

- 引入 Python 控制面、CGO，或用慢 LLM 调用做 8 分箱源码性能代理打分。
- 改造 `internal/gateway` 思考方言、`internal/scheduler` 多卡调度器或 `internal/tools` MCP 工具签名。
- 放宽 T2 进程隔离 ABBA/BAAB 配对、256 MB L2 冷刷或替换现有 Rust 7 态判决语义。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：`internal/proc`、`internal/store`、`internal/probe`、`internal/tools`、`internal/gateway`、`internal/scheduler`（读自 `CLAUDE.md` 与 `docs/arch-contract.json`）。
- 保持 `CGO_ENABLED=0`、零 Python 控制面，允许纯 Go `modernc.org/sqlite`；SQLite v3→v4 迁移必须对旧库幂等无损（读自 `internal/store/db.go`）。
- 兼容既有 `OptimizeConfig`、CLI 子命令及 Rust `karsi-ipc/v1` 请求字段（读自 `crates/karsi-core/src/ipc.rs`、`cmd/kernel-agent-rsi/main.go`）。
- 交付前必须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`（含 `leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| Masked-UCB + 5D 簇中心抽样替代逐候选全量剖析 | 降低国产卡 `mcprofiler`/`ncu` 开销并屏蔽已饱和维度动作臂 | 沿用无掩码 UCB1 且逐个剖析：饱和维度空转、剖析耗时失控 |
| SQLite v4 增量列 + 幂等迁移承载 Q1/Q2 与双门限 | 复用现有 `internal/store` `slow_fast_pairs`，旧库自动平滑升级 | 另建独立记忆库或破坏重建表：违反单一存储规范面并丢历史数据 |
| `>10×` 加速仅打审计标记并阻断入长期记忆 | 拦截静默作弊污染记忆，同时不误杀合法算法复杂度化简 | 一律判 `CHECK_MEASUREMENT`：会误杀合法代数化简带来的真实大提速 |

## 设计矩阵

| 目标 \ 设计参数 | P1 Rust IR/DSL/异常 | P2 L0 store v4 | P3 L1 沙箱与5D聚类 | P4 L3 search 闭环 | P5 L4 CLI与门禁 |
|---|---|---|---|---|---|
| 1 IR 归因、异常标记与 DSL 规则 | X | | | | |
| 2 SQLite v4 防污染双价值记忆 | | X | | | |
| 3 沙箱加固与 5D 簇中心抽样 | X | | X | | |
| 4 Masked-UCB 与搜索记忆闭环 | X | X | X | X | |
| 5 CLI 入口与五项门禁 | X | X | X | X | X |

## 验收标准

1. 当输入含标量回退或高屏障数的 PTX/LLVM IR、含 `T.serial` 规约/未发射 `@triton.jit` 的源码或 `>10×` 加速比样本时，系统输出正确瓶颈分类、`KP18–KP21` 命中与 `anomaly_speedup_audit` 标记，且 `metax` 按 `arch-spec` 使用 Wave64。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml`。
2. 当向旧 v3 SQLite 库升级并写入未满足全 shape 单调或 `E_lib<105%`/`ρ<0.40` 的 `SlowFastPair`，或某条目连续 3 次召回失败时，系统无损升级至 v4、拒收低质条目、按 `arch_tag`/`wave_width` 一票否决错配条目并自动停用连续失败条目。验证：`go test -race ./internal/store/...`。
3. 当开启候选先行与线程数守卫并传入 10 个 5D 行为点时，系统先执行候选再执行参考、检出新增后台线程并稳定选出 `K=3` 个簇中心。验证：`go test -race ./internal/adapter/... ./internal/profiler/... ./internal/probe/...`。
4. 当运行长程搜索且当前最优算子 `IOU>=0.75` 或处于修错/提速阶段时，系统 Masked-UCB 屏蔽访存饱和臂、按 Q1/Q2 模式召回记忆、仅对簇中心触发剖析并注入 IR 归因摘要。验证：`go test -race ./internal/search/...`。
5. 当执行 `diag ir`、`memory rewind-import` 与全套仓内门禁时，CLI 输出结构化结果且 5 项门禁零失败。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | Rust `karsi-core` IR 归因、`>10×` 异常标记、`KP18–KP21` | 1 |
| M2 | L0 `internal/store` SQLite v4 幂等迁移与双门限/Q1/Q2 记忆 | 2 |
| M3 | L1 `internal/adapter`/`internal/profiler` 沙箱加固与 5D 簇中心 | 3 |
| M4 | L3 `internal/search` Masked-UCB、IR 注入与双价值记忆闭环 | 4 |
| M5 | L4 `cmd/kernel-agent-rsi` CLI 入口与全套五项门禁 | 5 |

## 待决定

- 双门限准入默认值：未提供 `E_lib`/`ρ` 时仅强制全 shape 单调不退化，提供时强制 `E_lib>=105%` 且 `ρ>=0.40`？（已定：按推荐值执行）
- 块级 DSL T0 规则 `KP18–KP21`：是否本次一并合入 Rust `karsi-verify lint kernel` 并由 `arch-spec` 读取 `warp_size`？（已定：按推荐值执行）
- `>10×` 异常加速比处置：仅打 `anomaly_speedup_audit` 标记并阻断自动入长期记忆，还是降级判决为 `CHECK_MEASUREMENT`？（已定：按推荐值执行）
- 确认后交付范围：按 M1–M5 一次性完成实现、跑通 5 项门禁并提交推送 `origin/main`？（已定：按推荐值执行）
