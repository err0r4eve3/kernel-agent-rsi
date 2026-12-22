# Agent 框架审计修复（29 项）

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

2026-12-22 审计在 main 64ce609 上找到 12 个高危（A1–A12）和 17 个中危（B1–B17）问题：续跑死循环、断流当成功、bench 变孤儿进程、参数扫描不执行、未复测的候选成为 Best、密钥进入评测子进程。用户要求全部修完。证据在 `scratch/2026-12-22-agent-framework-audit/report.md`。

## 目标

1. 子进程有统一所有权：超时或中断后全部清理，密钥默认剥离，输出有上限。
2. 评测结果可信：基础设施故障与候选错误分开，缓存键完整，回复与请求一一对应，同一 GPU 跨进程互斥。
3. LLM 网关只把完整回复当成功，并遵守限流；密钥只经规则允许的协议发出。
4. 搜索主循环可以续跑、可以取消，提议绑定父版本，Best 只取复测通过的候选。
5. 中继只接受本机来源的写入，失败调用不消耗卡片。

## 非目标

- 审计未覆盖的部分：记忆与 RSI、判决防作弊、MCP、`lint.rs`、`oracle.rs`。
- 合并 `feat/agent-perf` 与三个 `feat/wt-*` 分支。
- 改动 Rust 判决语义和 SQLite 表结构。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 依赖。规范包各管各的：`internal/proc` 管子进程，`internal/store` 管存储，`internal/gateway` 管 LLM 出站，`internal/scheduler` 管进程内槽位，`internal/probe` 管预检，`internal/tools` 管工具（读自 `docs/architecture.md`）。
- CLI 开关、`OptimizeConfig` 的 JSON 键、adapter spec 键保持兼容；旧状态文件能加载，无法安全加载时报出原因。
- `karsi-propose/v1` 外部提议命令仍能读到自己的 API key（读自 `internal/search/proposer.go`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 按名称模式剥离密钥变量，提议命令显式保留 | 厂商工具链依赖大量环境变量 | 环境白名单：会让 CUDA、MACA、ROCm 适配器失效 |
| 只有启动失败和 control 失败算基础设施故障，候选超时仍算候选失败 | 候选死循环是常见的真实缺陷 | 超时一律算基础设施：挂死的候选会一直重试 |
| GPU 互斥用设备级 `flock`，放在 `internal/adapter` | 覆盖 CLI、MCP、autotune 全部入口 | 只改 `internal/scheduler`：多数入口不经过它 |
| 收益先记为暂定，复测通过后才写入长期经验 | 避免写入再撤回 | 复测失败后删除：崩溃时会留下错误经验 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/proc` | P2 adapter 与 funnel | P3 `internal/gateway` | P4 `internal/search` 与 CLI | P5 `internal/relay` |
|---|---|---|---|---|---|
| 1 子进程所有权 | X | | | | |
| 2 评测结果可信 | X | X | | | |
| 3 网关回复完整 | | | X | | |
| 4 搜索主循环 | X | X | X | X | |
| 5 中继写入 | | | | X | X |

## 验收标准

1. 当外层超时、ctx 取消或 CLI 收到 SIGINT 时，系统在 5 秒内清理全部评测步骤进程；评测步骤读到的密钥变量为空。验证：`go test ./internal/proc ./internal/adapter` 与真实 CLI 发 SIGINT（A9–A11、B14）。
2. 当检查器缺失、参考生成失败、harness 改变、worker 多发一行、oracle 文件缺失或两个进程抢同一 GPU 时，系统分别报基础设施错误、重新生成、重新编译、拒收旧回复、判不通过、排队执行；multi-case 执行已配置的防护。验证：`go test ./internal/adapter ./internal/funnel`（A12、B10–B12、B15–B17）。
3. 当流在结束标记前中断时，系统重试，仍失败则返回错误；429 按 `Retry-After` 等待，500 与 529 重试；出站网关拒绝明文降级并逐块转发超过 60 秒的流。验证：`go test ./internal/gateway`（A8、B2、B8、B9）。
4. 当带 `--state-file` 续跑、预取、只给 `tune_space`、LLM 持续失败或复测失败时，系统分别正常推进且旧源码不变、按请求时的父版本应用、执行扫描、提前报错退出、回退到已复测候选或 root。验证：`go test ./internal/search`（A1–A7、B1、B3–B5）。
5. 当跨源请求写入中继或 LLM 调用失败时，系统返回 403，卡片次数不变；`hashline_edits` 受同一套护栏约束。验证：`go test ./internal/relay`（B6、B7、B13）。
6. 当运行仓内门禁时，全部零失败。验证：`./scripts/arch_lint.sh && ./scripts/real_boundary_audit.sh && make test && make test-race && make check`。

## 待决定

- 无
