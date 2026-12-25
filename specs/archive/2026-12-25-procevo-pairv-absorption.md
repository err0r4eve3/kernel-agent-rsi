# 吸收 ProcEvo 过程信用归因与 PAIR-V 探针/伪依赖诊断机制

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

对照 ProcEvo（`arXiv:2612.36225v1`）与 PAIR-V（`arXiv:2612.23059v1`），`kernel-agent-rsi` 存在四处缺口：`crates/karsi-core/src/diag.rs` 缺少对比式 `diff_lowered_ir` 实现度校验与分配后 WAR/WAW 物理寄存器伪依赖诊断；`internal/rsi/gate_tracks.go` 未拦截 `ir_noop` 或未归因的寄存器伪依赖阻塞入库；`internal/datarsi/ingest.go` 未区分劣化后局部恢复与突破历史峰值，且缺少检查表成熟度与反自证抑制；`internal/search/campaign_rsi_bridge.go` 在 `quick PASS_FASTER` 时即锁死 `CreditedSHAs[sha]` 并记 `helpful`，导致后续 `score INCORRECT`/退化逃脱惩罚，且 MCP 缺少聚焦只读 `diag_ir` 工具。

## 目标

1. 在 `L0`（`crates/karsi-core` 与 `internal/verify`）实现 `amdgcn`/`sass`/`riscv-v` 格式识别、区分标量基址与真 RAW 依赖的 WAR/WAW 伪依赖诊断、F1–F5 机会标签及 `diff_lowered_ir` 实现度对比。
2. 在 `L1`（`internal/rsi` 与 `internal/datarsi`）实现经验卡 IR 实现度门禁与 ProcEvo 双通道确定性过程信用（死区、历史峰值突破、检查表成熟度归约、反自证抑制、语义退化与轨迹相对门控）。
3. 在 `L3`（`internal/search` 与 `internal/mcp`）实现 `quick->score` 两段成熟度结算与历史峰值进展门禁，并经 `internal/mcp` 暴露聚焦只读 `diag_ir` 工具（受 `Server.Roots` 隔离）及 `<hint>` 引导。
4. 在 `L4`（`cmd/kernel-agent-rsi`）接入 `diag ir-diff` 子命令并通过全量构建、竞态测试与 `A1–A8`/`C1–C12` 架构真边界门禁。

## 非目标

- 不引入在线 LLM 裁判提取器或外部奖励模型（保持控制面确定性与零额外弱模型开销）。
- 不引入 RTL 仿真器或修改 `internal/store` 的 SQLite 表结构（过程信用在内存归约并写入导出与审计结果）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：存储归属 `internal/store`，探针归属 `internal/probe`，子进程隔离归属 `internal/proc`，工具面归属 `internal/tools` / `internal/mcp`，出站 LLM 网关归属 `internal/gateway`，排他调度归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译与零 Python 控制面；保留 `test_diagnose_lowered_ir_ptx_and_llvm`、`v5_survey_absorption_test.go` 与 `normative_rsi_closure_test.go` 既有契约断言。
- `internal/datarsi/process_credit.go` 新增辅助函数保持包内非导出，遵守 `C9` 零孤儿导出门禁；`diag_ir` 的 `path`/`control_path` 经 `Server.Roots` 校验。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 确定性静态指令流分析实现 F1–F5 与 WAR/WAW 诊断 | 无硬件计数器与 RTL 时仍可检出 `ir_noop` 和寄存器复用阻塞 | 接入 RTL 仿真器：不适用于真实 GPU 与容器无 RTL 环境 |
| 离线 `datarsi` 与在线 `campaign_rsi_bridge` 用确定性检查表归约 | 吸收 ProcEvo 核心反自证与峰值区分，零额外 LLM 调用延迟 | 引入每步 DeepSeek-V3.2 提取器：增加慢弱模型成本与不确定性 |
| `quick PASS_FASTER` 改为暂存引用，待 `score` 终审结算 | 修复 `CreditedSHAs` 早锁导致 `QuickScoreGateGap` 残留 `helpful` 的真实缺陷 | 每次 `quick` 直接改写 `helpful`：单形状过拟合会污染全局经验 |
| `diag_ir` 同时登记进 `focusedTools`、`nonPathArgs` 与 `wantReadOnly` | 满足 `C10` `<hint>` 可达性与 `Server.Roots` 路径沙箱测试 | 仅加在 CLI：聚焦代理在战役内无法直接调用检查 `ir_noop` |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 探针/伪依赖/IR 差分 | P2 `L1` 实现度门禁与过程信用 | P3 `L3` 在线成熟度结算与 `diag_ir` | P4 `L4` CLI `diag ir-diff` 与验收 |
|---|---|---|---|---|
| 1 L0 探针机会与 IR 差分 | X | | | |
| 2 L1 门禁与双通道过程信用 | X | X | | |
| 3 L3 在线归因与聚焦 `diag_ir` | X | X | X | |
| 4 L4 CLI 接线与全门禁验收 | X | X | X | X |

## 验收标准

1. 当输入含跨单元交错、WAR/WAW 伪依赖、标量地址基址或编译器消除改动的 IR/汇编时，`karsi-verify` 与 `internal/verify.DiffLoweredIR` 正确识别格式与 F1–F5 机会、不将标量地址误报为 WAR，且在骨架等价时返回 `ir_noop=true`。验证：`cargo test --workspace` 与 `go test ./internal/verify/...`。
2. 当证据含 `ir_noop` 或未归因的 `PostRAFalseDepBlocked` 时，`EvaluateCandidateCard` 拒收；当轨迹含劣化后局部恢复、自证重复提交或 `quick->score` 退化时，`datarsi` 归约器正确抑制突破奖、累计 `suppressed_self_cert_steps` 并标记 `semantic_regression`。验证：`go test ./internal/rsi/... ./internal/datarsi/...`。
3. 当同一源码先 `quick PASS_FASTER` 后 `score INCORRECT` 时，`settleSubmissionAttribution` 记 `bump_harmful` 而非残留 `helpful`；当 `diag_ir` 收到越界路径或软链时被 `Server.Roots` 拒绝，且 `focusedTools` 可调用。验证：`go test -race ./internal/search/... ./internal/mcp/...`。
4. 当运行 `kernel-agent-rsi diag ir-diff` 与全量门禁时，CLI 输出结构化差分且 `make test`、`make test-race`、`make check`、`leak-check` 全部退出码 0。验证：`make test && make test-race && make check && ./bin/kernel-agent-rsi leak-check .`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 实现 P1 `crates/karsi-core` 与 `internal/verify` 静态分析与 `diff_lowered_ir` | 1 |
| M2 | 实现 P2 `internal/rsi` 实现度门禁与 `internal/datarsi` 双通道过程信用 | 2 |
| M3 | 实现 P3 `internal/search` 在线成熟度结算与 `internal/mcp` `diag_ir` | 3 |
| M4 | 实现 P4 `cmd/kernel-agent-rsi` `diag ir-diff`、独立审查、全量门禁、归档并推送 `origin/main` | 1–4 |

## 待决定

- 无（按默认值执行）。
