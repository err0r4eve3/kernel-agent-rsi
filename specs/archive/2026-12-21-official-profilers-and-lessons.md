# 官方 Profiler 接入与揭榜挂帅经验补齐（v0.4）

状态：已交付　日期：2026-12-21　时间预算：2 个会话

## 问题

当前 v0.3 已固化隔离配对、7 态判决、双向 Variant Zoo、三层记忆与单卡队列，但缺少公开官方 GPU profiler（`ncu`/`nsys`/`mcprofiler`/`rocprofv3`）接入与物理瓶颈诊断，导致代理无法按瓶颈选杠杆；同时对照过往高强度算子竞赛复盘，仍存在 3 处静默空操作/缺测漏判（`verdict.rs` 跳过 `None` 签名、`gpu_exec.go` 无产物退化签名与无冲刷伪造 `pre_call_flushes`），且缺少已定价查重、混合效应扫描、低成本编译筛与 `VERDICT.md` 输出。

## 目标

1. 新增零 Python、零 CGO 的 `internal/profiler` 与 `kernel-agent-rsi profile`（CLI + MCP `profile_analyze`），接入公开官方 profiler：`ncu`、`nsys`、`mcprofiler`、`rocprofv3` 及 `custom` 模板，支持进程组隔离采集与离线 `--parse-file` 零 GPU 解析，输出统一契约 `karsi-profile/v1`。
2. 在 Rust `karsi-core` 新增 `profiler` 分析模块（IPC `analyze_profile`）：计算三限驻留线程数与单波判据（`waves <= 1`）、显式自报缺失维度与上界、内置 `mcprofiler` 固定采样窗口 `Total Cycles` 失真警示、给出瓶颈分类与杠杆/反模式提示，并衔接 `byte_floor`/`roofline`。
3. 修复 3 处静默漏判：`verdict.rs` 在 `control/candidate_native_signature` 缺失时强制 `CHECK_MEASUREMENT`；`gpu_exec.go` 要求 `compile_cmd` 产出真实产物才给签名，且 `cold` 模式无真实冲刷证据时禁止自填 `pre_call_flushes == samples`（须显式声明 `bench_cmd` 自冲刷或配置 `flush_cmd`）。
4. 补齐竞赛高频工具链：`memory closed-index`（`mechanism_family × case` 已定价矩阵）、`memory mixed-effects`（扫描跨 case 同候选 GAIN+REGRESSION 线索）、`screen --compile-only`（影响半径签名 diff）与 `--allow-identical-cases` 透传、自动输出低熵 `VERDICT.md`，并清理 `SKILL.md`/文档残留旧 Python 命令。
5. 为 `adapter`/`queue` 增加可选宿主内存与可运行进程守卫（防编译期 GPU=0% 但宿主 OOM），并将 `profile` 精简结果作为 `kind="profile"` 归档到 L2 `episodes`。

## 非目标

- 不内置任何未公开硬件参数、内部 SDK 绑定、私有主机名或竞赛私有题面/源码（硬件参数全部经 `--arch-spec` 外部注入）。
- 不实现 GUI 报告渲染、自定义 kernel 源码自动改写器或在线多卡调度集群。
- 不修改既有 `karsi-ipc/v1` 向后兼容接口和 7 态判决既定优先级（仅收紧 `None` 签名漏判）。

## 约束与必须保持的契约

- 零 Python、零 CGO：`CGO_ENABLED=0 go test ./...` 与 `cargo test --workspace` 全绿，跨平台静态编译可用（读自 `Makefile`、`docs/decisions.md`）。
- 公开仓库零泄漏：`./bin/kernel-agent-rsi leak-check .` 必须 0 命中（读自 `crates/karsi-core/src/leak.rs`）。
- 既有 golden vectors 与 Variant Zoo 契约保持通过，任何判决修改仅允许收紧、禁止放松（读自 `testdata/golden_vectors.json`、`docs/evaluator-hardening.md`）。
- 官方 profiler 参数与解析格式仅依据公开文档与可复现离线夹具（`ncu --csv --page raw --units base`、`nsys stats --format csv`、`mcprofiler` 公开 JSON/CSV 报告、`rocprofv3 --stats --output-format csv`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| Go 负责官方 profiler 进程调度与 CSV/JSON 解析，Rust 负责物理模型与瓶颈裁决 | 复用现有 Go 进程组隔离与 Rust 确定性核心分工，保持单真值与零 CGO | 全放 Go 或引入 Python 解析脚本：违背单真值与零 Python 约束 |
| 硬件架构规格通过 `--arch-spec` 外部注入，缺项显式标覆盖面与上界 | 严格遵守公开仓库合规边界，并消灭“少一维却输出看似完整表格”的误导 | 按型号硬编码未公开硬件参数或静默忽略缺项：违反合规且重犯第 11 形态错误 |
| 冷态协议要求真实冲刷证据（`flush_cmd` 或 bench 自报 `pre_call_flushes`），禁止静默自填 | 杜绝“标签写 cold 实为暖态”的伪冷态污染，收口到 `CHECK_MEASUREMENT` | 无 `flush_cmd` 时默认按 `len(samples)` 填充：与历史 `FRESH=flush` 空操作同构 |
| 将 `closed-index` / `mixed-effects` 建在 L2 `episodes` 上，并保留 11 列 TSV 兼容 | 以不可篡改 L2 为真源，同时支持回扫历史混合效应候选并复用现有记忆检索 | 另起独立状态文件：造成多真源漂移与额外维护负担 |

## 验收标准

1. 当对 `ncu`、`nsys`、`mcprofiler`、`rocprofv3` 的公开格式离线夹具运行 `kernel-agent-rsi profile --backend <name> --parse-file <fixture> --arch-spec <spec>` 时，系统输出合规 `karsi-profile/v1` JSON，准确计算三限驻留线程数与单波判据、在缺失维度时显式标注部分覆盖与上界、并对 `mcprofiler` 的 `Total Cycles` 输出固定采样窗口警示。验证：`cargo test --workspace && CGO_ENABLED=0 go test ./internal/profiler/...`。
2. 当输入缺失 `control_native_signature` 或 `candidate_native_signature`、或 `adapter-cmd` 未产出真实编译产物、或 `cold` 模式未提供真实冲刷计数时，系统返回 `CHECK_MEASUREMENT` 或显式报错而不静默放行。验证：`cargo test --workspace && CGO_ENABLED=0 go test ./internal/adapter/... ./internal/funnel/... ./internal/verify/...`。
3. 当对包含混合效应与重复族的 L2 记忆库运行 `memory closed-index` 与 `memory mixed-effects`、以及对候选运行 `screen --compile-only` 与 `screen --allow-identical-cases` 时，系统准确输出覆盖矩阵、混合效应列表、逐 case 签名影响半径与低熵 `VERDICT.md`。验证：`CGO_ENABLED=0 go test ./internal/memory/... ./internal/funnel/... ./internal/mcp/...`。
4. 当运行全量构建、自检、零 GPU 演示、竞态测试与防泄漏扫描时，全部退出码为 0 且零泄漏。验证：`make check && make test && make test-race`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 修复 3 处静默漏判、透传 `--allow-identical-cases`、生成 `VERDICT.md` 与可选宿主内存守卫 | 2, 4 |
| M2 | Rust `profiler` 物理模型/瓶颈分析 + Go `internal/profiler`（`ncu`/`nsys`/`mcprofiler`/`rocprofv3`）+ CLI/MCP/L2 归档 + 离线夹具测试 | 1, 4 |
| M3 | `memory closed-index` / `mixed-effects`、`screen --compile-only` 影响半径 diff、文档/Skill 清理与全量验收 | 3, 4 |

## 待决定

- 已定：首批接入 `ncu` + `nsys` + `mcprofiler` + `rocprofv3` + `custom` 全部公开 profiler。
- 已定：揭榜挂帅未吸收的 5 项硬机制（含 3 处静默漏判修复）在本次规格一并补齐。
- 已定：硬件架构参数全部经 `--arch-spec <json>` 外部传入，不内置任何未公开硬件参数。
- 已定：Profiler 结果自动归档进 L2 `episodes`（原始大报告落 blob）并开放低熵 MCP 工具 `profile_analyze`。
