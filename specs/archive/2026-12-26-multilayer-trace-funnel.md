# 跨平台五层追踪链路与自上而下筛核画像漏斗

状态：已交付　日期：2026-12-26　时间预算：1 个会话（估计 1.5–2 小时）

## 问题

`origin/main`（`bd51891`）已有三级 Profiler 瀑布与单层诊断零件，但存在四处算子无关的框架断层：(1) `karsi_stage_trace.h` 在 `__MACA_ARCH__` 未接入原生 `__builtin_mxc_get_time()`，且 Rust `align_stage_trace` 仅接受 `ns`、缺按硬件跨度线性重标定 `cycles`；(2) `RunCascade` 仍先硬撞全量硬件 PMU，未先用低开销 Timeline Tracer 筛核早退或向 `ncu`/`mcProfiler`/`rocprofv3` 传入 Top-1 `--kernel-name`；(3) `ParseMcTracerJSON` 与 `karsi_py_eval.py` 丢弃 `correlation`、流间通信重叠与框架隐式胶水核因果；(4) `internal/store`、`internal/probe`、`internal/scheduler` 与 `internal/gateway` 之间缺 W3C `traceparent` 与标准 OTLP/Chrome Trace 导出。

## 目标

1. 在 `L0`（`examples/profilers/karsi_stage_trace.h`、`crates/karsi-core`、`internal/verify`、`internal/store`、`internal/probe`）补齐跨平台四段周期宏、DPM 免疫 `cycles->ns` 归一化、L1/L3/L4 通用瓶颈规则及零新增第三方 Go 模块的 W3C Span/OTLP/Chrome 导出。
2. 在 `L1` 与适配器共享层（`internal/profiler`、`examples/_shared/karsi_py_eval.py`）实现多核时间线 `correlation`/重叠/胶水核解析、L3 筛核 → L2 定向 PMU（含 `launch_bound` 早退）自上而下瀑布与 `cache_dir` L1 周期追踪融合。
3. 在 `L2/L3`（`internal/gateway`、`internal/scheduler`、`internal/search`）贯通 W3C `traceparent` 传播、调度收据与网关审计 `trace_id`/`span_id` 关联，并提供 `CampaignService.Trace`。
4. 在 `L4`（`cmd/kernel-agent-rsi`）打通 `campaign trace --format otlp|chrome|summary` 与 `profile --backend auto`，通过全量测试、竞态、架构与防泄漏门禁。

## 非目标

- 引入 `go.opentelemetry.io/otel` SDK 或常驻 Collector（沿用纯 Go `modernc.org/sqlite` 与 `CGO_ENABLED=0` 标准库直出 JSON）。
- 在纯净 ABBA 计时进程挂载 `mcTracer`/Kineto/OTel 钩子（维持计时进程与画像进程隔离）。
- 修改 `internal/store/schema.sql` 表结构或升级 `SchemaVersion`（当前保持 12），以及新增 MCP 顶层工具（守住 `internal/tools` 聚焦计数契约）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：探针归属 `internal/probe`，子进程隔离归属 `internal/proc`，持久化归属 `internal/store`，工具 Schema 归属 `internal/tools`，出站 LLM 网关归属 `internal/gateway`，槽位锁与收据归属 `internal/scheduler`。
- 不新增第三方 Go 模块，保持 `CGO_ENABLED=0` 与零 Python 控制面；`internal/*` 零孤儿导出（`C9`），SQLite 读写闭环（`C8`），CLI `usage()` 与分派一致（`cli_contract_test.go`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 自上而下 `L3 筛核 -> L2 定向 PMU` 并在 `launch_bound` 时早退 | 免跑非热点子核与受限核的多趟重放；L2 失败直接复用已采 L3 结果 | 先撞全量 L2 失败再退 L3：多子核算子多趟耗时高且浪费权限探测 |
| W3C `trace_id`/`parent_span_id` 存 `metrics_json` 与 `gateway_audit.jsonl` | 零 DDL 迁移、不与并行分支 `feat/top-motion` 冲突 | 新增 SQLite `spans` 表：强耦合 schema 升级并增加 `C8` 风险 |
| L1 `cycles` 按单次硬件 `hw_end_ns - hw_start_ns` 线性重标定 | 消除动态调频（DPM）导致的周期—纳秒换算失真 | 写死静态标称频率：调频下会产生系统性偏移 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0 周期归一化与 W3C Span 底座 | P2 L1/Adapter 自上而下筛核与胶水核归因 | P3 L2/L3 跨层 traceparent 贯通 | P4 L4 CLI 与全门禁验收 |
|---|---|---|---|---|
| 1 L0 周期归一化与 W3C Span 底座 | X | | | |
| 2 L1/Adapter 自上而下筛核与胶水核归因 | X | X | | |
| 3 L2/L3 跨层 traceparent 贯通 | X | | X | |
| 4 L4 CLI 与全门禁验收 | X | X | X | X |

## 验收标准

1. 当输入 `time_unit="cycles"` 的 `stage_trace.json`（含 `hw_start_ns`/`hw_end_ns`）及含 `implicit_glue_pct`/`comm_overlap_ratio`/`phase_gmem_wait_pct`/`phase_shmem_wait_pct` 的画像时，系统完成 DPM 免疫换算与瓶颈建议生成，且 `karsi_stage_trace.h` 过 T0 `karsi-verify lint kernel`。验证：`cargo test --workspace && ./target/release/karsi-verify selftest && ./target/release/karsi-verify lint kernel examples/profilers/karsi_stage_trace.h`。
2. 当输入多子核 Chrome Trace / Kineto JSON 或在 `RunCascade` 中同时存在不同后端的 L3 与 L2 时，系统解析多核占比、胶水核因果与通信重叠，先跑 L3 并定向传入 Top-1 核名或 `launch_bound` 早退，且 L2 拒跑时不重跑 L3；`cache_dir` 内的 `stage_trace.json`/`phase_cycles.json` 自动融合进摘要。验证：`go test ./internal/profiler/... && python3 -m unittest discover -s examples/_shared -p 'test_*.py'`。
3. 当运行包含提交、`scheduler` 槽位、`probe` 画像与 `gateway` 代理审计的战役并调用 `campaign trace --format otlp|chrome|summary` 时，系统输出带有效 W3C `traceId`/`spanId`/`parentSpanId` 父子链与画像 Exemplar 属性的 JSON。验证：`go test -timeout 120s ./internal/store/... ./internal/gateway/... ./internal/scheduler/... ./internal/search/... ./cmd/kernel-agent-rsi/...`。
4. 当执行全仓构建、竞态检测、架构/边界审计与防泄漏扫描时，系统全部退出 0 且零新增告警。验证：`make test && make test-race && make check`。

## 待决定

- 无
