# MACA 微架构知识沉淀、KP22–KP25 静态规则与 mcProfiler/mcTracer 增强

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

调研报告《沐曦 C500/C600 微架构与算子优化》与《跨平台 Agent 算子优化框架调研》揭示了仓内尚缺的 3 块 MACA 实战能力：缺少脱敏的 XCORE 寄存器墙/`STALL_001–007`/`TRAP_01–08` 知识卡与 Day-0 探针模板；`lint.rs` 与 `diag.rs` 尚缺 `mcMalloc>=2MB` 未清零、硬编码 SM 网格、TileLang FP16 累加、FlagTree `BLOCK_M=8`/`num_warps>16` 拦截及 `mxcc --dlink-asm` MMA 计数；`mcprofiler.go` 与 `profiler.rs` 未覆盖真实 PMU 键名（含 `shared_memeory_occupancy`）与 `mcTracer` 时间线解析。

## 目标

1. 在 `kb/` 与 `examples/maca_adapter/` 沉淀脱敏的 XCORE 规则卡、移植陷阱卡及 Probe 1A/1B/1C 模板，并用 `internal/kb` 测试验证检索命中。
2. 在 Rust `karsi-core` 补齐 MACA 专属静态规则 `KP22–KP25`（避开并行 `v5` 规格预留的 `KP18–KP21`）与 `mxcc --dlink-asm` 资源/MMA 计数解析（同步 Go `CompilerDiagReport`）。
3. 在 Go `internal/profiler/mcprofiler.go` 补齐真实 PMU 键名与 `mcTracer` 时间线解析，在 Rust `crates/karsi-core/src/profiler.rs` 补齐 `STALL_001/002/005` 诊断 lever。
4. 通过仓内全部 5 项门禁并完成文档 2 的 `metax` Wave64 漏项修正与 45 篇文献核验。

## 非目标

- 不触碰并行代理草案 `specs/2026-12-22-kernel-agent-v5-survey-absorption.md` 规划的 `KP18–KP21`、SQLite v4、Masked-UCB、`diag ir`、`memory rewind-import`。
- 不将 C500/C600 未公开硬件常数、个人路径或凭据硬编码进公开仓库，一律走 `--arch-spec` 外部注入。
- 不引入 Python 控制面或 CGO，不改变现有 `KP01–KP17` 语义与 Rust 7 态判决逻辑。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：新增/修改仅落在 `L0`（`kb`、`internal/verify`、`crates/karsi-core`）与 `L1`（`internal/profiler`）及 `examples/maca_adapter/`；不改动 `internal/probe`、`internal/store`、`internal/tools`、`internal/gateway`、`internal/scheduler`、`internal/proc`（读自 `docs/arch-contract.json` 与 `CLAUDE.md`）。
- 保持 `CGO_ENABLED=0`、零 Python 控制面，允许纯 Go `modernc.org/sqlite`；`examples/` 引用路径与内核须过 `real_boundary_audit.sh` C1/C2。
- 交付前必须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`（含 `leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 新静态规则编号用 `KP22–KP25` | 避开仓内并行 `v5` 规格预留的 `KP18–KP21`，零冲突合并 | 复用 `KP18–KP21`：会与并行代理发生规则编号冲突 |
| `mcTracer` 在 `internal/profiler/mcprofiler.go` 内复用 `karsi-profile/v1` | 保持单后端 `mcprofiler` 契约，不扩新子命令与包 | 另建 `mctracer` 包或 CLI：增加维护面且破坏现有协议简洁性 |
| 未公开硬件常数全部留空并配 Probe 1A/1B/1C | 遵守脱敏与实测校准铁律，避免误导 Agent 优化决策 | 将二手网页算力/带宽写入代码默认值：违反仓库安全与准确性约定 |

## 设计矩阵

| 目标 \ 设计参数 | P1 KB与Day-0探针 | P2 KP22-25与dlink解析 | P3 mcProfiler与mcTracer | P4 五项门禁与核验 |
|---|---|---|---|---|
| 1 知识卡与探针沉淀 | X | | | |
| 2 静态规则与编译账本 | | X | | |
| 3 PMU键名与时间线诊断 | | | X | |
| 4 门禁、文档修正与查重 | X | X | X | X |

## 验收标准

1. 当检索 `mtreg streg shared_memeory_occupancy STALL_001` 与 `TRAP_06 mcMalloc interleave4 block_m=8` 时，新 KB 卡进入 top-3；`examples/maca_adapter/probes/` 含 3 个探针模板且 C1/C2 全绿。验证：`go test ./internal/kb/... && ./scripts/real_boundary_audit.sh`。
2. 当对 `language=maca` 或 `target_warp_size=64` 的源码运行 lint 时，`KP22–KP25` 精确命中对应反模式且合规写法零误报；`parse_compiler_diag` 正确解析 `mtreg`/`streg`/`wsm`/`bsm`/`MT`/`ST` 与 `mma_inst_count`。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml && go test ./internal/verify/...`。
3. 当传入含真实 PMU 键名（`shared_memeory_occupancy`、`l2c_duty_ratio`、`dpc_computing_cycles_imbalance`）或 `traceEvents` 的 JSON 时，`internal/profiler` 与 Rust `analyze_profile` 输出 `STALL_001/002/005` 对应建议且不误报。验证：`go test -race ./internal/profiler/... && cargo test --manifest-path crates/karsi-core/Cargo.toml`。
4. 当运行全部 5 项门禁时零失败、`leak-check` 0 命中。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 待决定

- 无（用户已回复 `123` 确认全部落地）。
