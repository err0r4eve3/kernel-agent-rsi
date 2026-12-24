# MAGOS 与 NeMo Gym v0.7.1 全量机制吸收

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 1–2 小时）

## 问题

对照 `AgibotTech/MAGOS`（arXiv:2612.36795）与 `NVIDIA-NeMo/Gym v0.7.1`（含 Siemens Fuse EDA 实证），当前底座存在 4 处缺口：（1）持久核/融合核缺 `DAG+FIFO` 静态死锁判环、零重编译两堆 HEFT 队列搜索及软硬采样因果时钟对齐；（2）Paged KV / 有状态算子评测缺历史只读区零篡改哨兵、重置双回放一致与多步无重同步连续自回归门禁；（3）`internal/gateway` `LLMClient.doHTTP` 传输错误未剥离 URL `?query` 参数，`internal/datarsi` 未将基础设施故障、测量漂移与断链回合标记 `mask_sample` 屏蔽出 RLVR 训练臂；（4）战役报告缺单次有效提交耗费回合数与驳回率等工具效率指标。

## 目标

1. `crates/karsi-core` 与 `internal/verify` 提供 `DAG+FIFO` 死锁判环（输出环路证人）、字节重定标两堆 HEFT 队列去重规划及硬件 PM 采样与软件阶段时间戳因果包络对齐。
2. `internal/adapter`、`internal/funnel`、`internal/profiler` 与适配器模板落实有状态/Paged 历史只读哨兵、重置双回放与多步连续自回归硬门禁，以及编译期零开销阶段打点对齐。
3. `internal/gateway` 剥离全部出站 URL `?query` 凭据与传输错误串，`internal/datarsi` 对基础设施/漂移/断链样本执行 fail-closed `mask_sample` 标注与训练臂过滤，并固化 `internal/tools` / MCP 显式绑定无绕过守卫。
4. `internal/search`、`internal/relay` 与 `cmd/kernel-agent-rsi` 接通 `bench schedule-plan` 零重编译队列搜索、`profile --stage-trace` 阶段归因、中继 URL 脱敏及战役轨迹回合效率统计。

## 非目标

- 引入 NeMo Gym 的 Python 3.13 + Ray + 多 `uv` venv 运行时或零隔离 `LocalProvider`。
- 照搬 MAGOS 的纯 BF16 静态维度硬编码、CuTe inline PTX 绑定或取消账本封存哈希校验。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：子进程隔离走 `internal/proc`，SQLite 持久化走 `internal/store`（Data RSI 扩展表在 `internal/datarsi` 幂等迁移），探针走 `internal/probe`，工具注册走 `internal/tools`，唯一出站 LLM HTTP 走 `internal/gateway`，资源准入与队列槽位走 `internal/scheduler`；保持 `CGO_ENABLED=0` 与零 Python 控制面。
- 全部新增校验与优化 API 须有非测试生产调用方，且通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `crates/karsi-core` 实现 `DAG+FIFO` Kahn 判环、两堆 HEFT 去重规划与因果时钟包络对齐 | 保持零 Python 控制面确定性，毫秒级拦截跨队列死锁并跳过等价队列重复 GPU 评测 | 嵌入 Python `agent/` 脚本进控制面：破坏静态单二进制与 `arch_lint` 契约 |
| 在 `eval_rules.py` 与 `internal/funnel` 双端执行只读历史哨兵与多步自回归 fail-closed 拦截 | 防止单步容差合格但踩脏非活跃 KV 页或跨步循环状态的坏核晋级 | 仅靠放宽/收紧单步 `atol`：无法检测未读历史页越界写与多步累积发散 |
| `internal/datarsi` 在 `A_raw` 保留 `mask_sample=true` 标注、在 `B/C/D` 训练臂自动剔除被屏蔽样本 | 兼顾原始审计溯源与 GRPO/蒸馏零故障负例污染，对齐 NeMo Gym `should_mask_flagged_samples` | 把 `CHECK_MEASUREMENT`/`INFRA` 当 `-1.0` 负例训进策略：惩罚正确策略并扭曲优势估计 |
| 在独立 `git worktree` 开发并复用 `bench schedule-plan` 与 `profile --stage-trace` 入口 | 与主工作区并行 `Fast RSI Loop` 物理隔离，同时满足 CLI `usage()` 契约守卫 | 在共享脏工作区直接叠改：易与并行会话产生未提交冲突 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `karsi-core` 判环调度与时钟对齐核 | P2 `adapter`/`funnel`/`profiler` 有状态门禁与阶段打点 | P3 `gateway` URL 脱敏与 `datarsi` `mask_sample` 门禁 | P4 `search`/`relay`/CLI 零重编译队列搜索与回合效率 |
|---|---|---|---|---|
| 1 L0 判环调度与时钟因果对齐 | X | | | |
| 2 L1 有状态门禁与零开销阶段追踪 | X | X | | |
| 3 网关 URL 脱敏与训练故障屏蔽 | X | | X | |
| 4 零重编译搜索 CLI 与回合效率统计 | X | X | X | X |

## 验收标准

1. 当输入含跨 worker 互锁队列或单 pass PM 带宽采样与软件阶段时间戳时，`karsi-verify` 与 `internal/verify` 检出精确 `DAG + FIFO` 死锁环证人、对等价队列去重并算出因果时钟偏移窗口与阻塞阶段。验证：`cargo test --workspace`、`./target/release/karsi-verify selftest` 与 `go test ./internal/verify/...`。
2. 当候选内核篡改只读历史前缀页、重置回放不一致、多步连续步进发散，或开启 `KARSI_ENABLE_STAGE_TRACE` 采集阶段轨迹时，评测链路 fail-closed 判 `INCORRECT`（`error_stage="stateful_integrity"`）且 `profiler` 输出阶段阻塞对齐报告。验证：`pytest examples/flashinfer_trace_adapter/test_eval_rules.py` 与 `go test ./internal/adapter/... ./internal/funnel/... ./internal/profiler/...`。
3. 当出站端点 URL 含 `?key=` 触发传输报错或轨迹含基础设施/测量漂移/断链样本时，`internal/gateway` 审计与错误文本零 query 泄漏，`internal/datarsi` 标记 `mask_sample=true` 并在 `B/C/D` 臂剔除且 MCP 工具拒绝未注册参数注入。验证：`go test ./internal/gateway/... ./internal/datarsi/... ./internal/mcp/...`。
4. 当运行 `bench schedule-plan`、`profile --stage-trace` 或汇总战役会话日志时，系统对重复队列仅测 1 次并输出最优调度、阶段归因、脱敏中继错误与 `turns_per_valid_submit` 效率指标，且全仓门禁零警告通过。验证：`make test`、`make test-race`、`make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `crates/karsi-core`（`megakernel.rs` + `profiler.rs`）与 `internal/verify` IPC | 1 |
| M2 | `internal/adapter`、`internal/funnel`、`internal/profiler` 与 `eval_rules.py` / `karsi_stage_trace.h` | 2 |
| M3 | `internal/gateway` URL 脱敏、`internal/datarsi` `mask_sample` 与 `internal/mcp` 绑定守卫 | 3 |
| M4 | `internal/search`、`internal/relay`、CLI 子命令接线、全量门禁与独立对照审查 | 4 |

## 待决定

- 多步连续自回归校验默认步数设为 `K=4`（兼顾校验耗时与跨步累积误差检出，按默认值执行）。
