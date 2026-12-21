# kernel-agent-rsi v0.2：Go + Rust 评测底座、三层记忆与 RSI-Lint 架构规格

状态：已交付　日期：2026-12-21　时间预算：5 个会话

## 问题

在较弱/高性价比模型（如 Flash 级小模型）驱动 GPU 算子优化时，纯文字规则极易被绕过，单进程/全量孤立测速导致内环反馈慢且反复重测基线，11 列摘要台账缺少原始轨迹与出处导致记忆腐烂和错误自强化；同时 `agent-memory` 的三层可溯源记忆与 `claude-rsi` 的规则阶梯/Shadow Gate 尚未合入统一架构。需以 Go + Rust 零 CGO 分层架构重构核心，把确定性 Lint、三层记忆与 RSI 闭环建成一等公民。

## 目标

1. Rust 确定性核心（`crates/karsi-core` → `karsi-verify`）：通过无 CGO 的 JSON-lines IPC 提供 7 态判决引擎、UQ 剪枝/早停/路由数学、双向 Variant Zoo 数值核验（分位数、cosine+范数比、KL、字节下限）与强制机械 Linter（内核静态预检 + `memlint` 写入门 + 台账校验）。
2. Go 控制面与三层可溯源记忆（`cmd/kernel-agent-rsi` + `internal/memory`）：融合 `amem` 设计，文件为唯一真相源——L2 `episodes/` 只追加原始实验/diff/trace（含 SHA-256 与规则脱敏）、L1 `notes/` 派生机制笔记（`sources` 指回 L2）、L0 `index.md` 严控注入预算；建可重建 FTS5 检索缓存（`recall` 附带 L2 原文摘录），每次写笔记必经 Rust `memlint` 写入门，支持跨判分器版本非破坏性 `regrade`。
3. Go 执行编排与低熵代理接口（`internal/funnel`、`internal/queue`、`internal/mcp`）：打通 `T0 静态预检 → T1 快筛+基线缓存+UQ早停 → T2 隔离 ABBA/BAAB 终审` 分级漏斗、单卡 FIFO 文件锁队列（本地/SSH，同队列至多 1 个 `RUNNING`）、薄 JSON Adapter 协议与 stdio MCP server。
4. RSI 与 Lint 闭环（`internal/rsi`）：内建“规则 → 执行者”清单（`guard > lint > gate > prose`），提供离线 `dream` 整理暂存区与 `rsi gate` 影子评测（零回归校验 + 无记忆对照臂 + 备份与 `rollback`），让重复故障自动升格为可执行检查。
5. 提供零 GPU 端到端演示、双语文档与 Skill 更新，面向弱/快模型优化默认低熵输出，且全仓通过脱敏防泄漏检查。

## 非目标

- 不使用 CGO 混编 Go 与 Rust（坚持进程边界 JSON IPC，保障跨平台静态交叉编译）。
- 不建设多模型 SFT/GRPO 后训练管线、向量数据库或图形界面。
- 不依赖私有 `claude-rsi` 仓库或本机个人记忆目录；所有测试与回归夹具仅用合成/脱敏样本。
- 不直接编写特定 GPU 厂商私有驱动绑定（GPU 执行留在薄 Adapter 叶子层）。

## 约束与必须保持的契约

- 本机工具链已验证：`go 1.26.1`、`rustc 1.94.1`、`python3`（读自 2026-12-21 实测）；Go/Rust 核心可静态交叉编译至 Linux x86_64。
- 既有 Python 43 项单测与 7 态判决语义、`EXPERIMENTS.tsv` 11 列格式在过渡期保持兼容（读自 `kernel_agent_rsi/` 与 `tests/`）。
- 记忆写入门遵循 `amem`/`memlint` 约束：L2 episode 不可改写删除；缺失合法 `sources` 或命中安全降级（如放宽容差/跳过检查）由 `memlint` 拦截；规则脱敏不靠模型（读自 `agent-memory/specs/`）。
- T1 基线缓存仅用于快筛，T2 终审必须跑新鲜进程隔离 ABBA/BAAB 配对；单卡队列严格守单写者（至多 1 个 `RUNNING`）。
- RSI `gate` 在 `$HOME` 外独立工作目录运行，记忆类用例强制带无记忆对照臂，避免环境指令污染（读自 `agent-memory` M0 结论）。
- 公开仓库零私有路径/凭据/内部信息：`scripts/leak_check.py .` 必须 0 命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| Go 控制面 + Rust 核通过 JSON-lines IPC 解耦 | Go 强在队列/SSH/MCP/三层存储，Rust 强在强类型判决/数值 Zoo/静态 Lint，且避开 CGO 交叉编译痛点 | Go+Rust CGO 绑定：破坏静态交叉编译且增大构建与调试复杂度 |
| 将 `amem` 三层记忆 + `memlint` 写入门内建进 Go 核心 | 为弱模型提供紧凑 L0 索引 + 按需 L2 原文溯源，从写入路径阻断记忆腐烂与错误自强化 | 仅保留 11 列 TSV 摘要：无轨迹可查、无法重判且弱模型易重踩死胡同 |
| 机械规则全收口到 Rust `karsi-verify lint` 并配 `--selftest` | 一次编译供 CLI、写入门、队列前检与 CI 复用，把弱模型易违背的规则从文字升格为确定性拦截 | 分散脚本与提示词提醒：弱模型绕过率高且规则易漂移 |
| GPU 算子执行保持薄 JSON Adapter 协议 | 无缝对接现有 Python/Triton/TileLang 及未来 C++/CUDA 原生可执行体，核心零 GPU 可测 | 核心硬绑定 PyTorch/CUDA：失去零 GPU 演示与跨框架通用性 |

## 验收标准

1. 当向 Rust `karsi-verify` 传入 7 态判决、UQ 剪枝/早停/路由、双向 Variant Zoo（含余弦为 1 但范数翻倍等非法变异体）与 `lint`（内核预检/`memlint`/台账）夹具时，系统返回确定性 JSON 结果，合法变体 100% 通过、非法变异体与违规写入 100% 拦截。验证：`cargo test` 与 `karsi-verify selftest` 退出码为 0。
2. 当通过 Go `kernel-agent-rsi` 写入 L2 episode、派生 L1 笔记并执行 `verify`、`reindex`、`recall` 与 `regrade` 时，系统拒绝篡改 L2、阻断无效 `sources` 或安全降级笔记、重建索引后查询结果一致、`recall` 附带 L2 原文摘录、且 `regrade` 输出 2×2 分歧报告不覆写原记录。验证：`go test ./internal/memory/...` 通过。
3. 当运行分级漏斗 `screen`（带 `--cache-file`）与单卡队列 `queue enqueue/tick/drain/cancel` 驱动薄 Python Adapter 时，系统在 T1 命中基线缓存且按 UQ 早停淘汰劣质候选，晋级项触发 T2 新鲜隔离配对并输出 `promotion_stats`，队列任意时刻至多 1 个 `RUNNING` 且按 FIFO 完成。验证：`go test ./internal/funnel/... ./internal/queue/...` 通过。
4. 当客户端通过 stdio MCP 调用 `recall`、`note_write`、`lint`、`screen`、`queue_status` 时，系统返回符合预算的低熵结构化结果并实时触发写入门。验证：`go test ./internal/mcp/...` 与 CLI/MCP 往返测试通过。
5. 当对 `dream` 暂存笔记或新 Lint/评估规则运行 `kernel-agent-rsi rsi gate` 时，系统在 `$HOME` 外沙箱校验零回归并核对无记忆对照臂，通过后才 `apply` 并生成可恢复的 `rollback` 备份，失败则拒绝落盘。验证：`go test ./internal/rsi/...` 通过。
6. 当运行零 GPU 端到端演示、既有 Python 单测、Go/Rust 全量测试及防泄漏扫描时，全部通过且零泄漏。验证：`cargo test && go test ./... && python3 -m unittest discover -s tests && python3 scripts/leak_check.py .` 退出码均为 0。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | Rust 核心 `crates/karsi-core`（verdict/uq/oracle-zoo/lint/IPC）与 `cargo test` | 1 |
| M2 | Go 三层记忆与档案 `internal/memory`（L0/L1/L2、FTS5、`memlint` 门、`regrade`） | 2 |
| M3 | Go 控制面（`funnel`、`queue`、`runner`、薄 Adapter、stdio MCP）与集成测试 | 3, 4 |
| M4 | Go RSI 环路（`enforcers`、`dream` 暂存、`rsi gate`、回滚）、演示、双语文档与归档 | 5, 6 |

## 待决定

- 已定：过渡期新增 Go/Rust 目录并与现有 `kernel_agent_rsi/` 并行共存，待 M3 对等后再瘦身为纯 `adapters/python/`。
- 已定：Go 主命令保留 `kernel-agent-rsi`，Rust 核命名 `karsi-verify`。
- 已定：Go 端 FTS 检索优先用纯 Go `modernc.org/sqlite`（零 CGO），若 FTS5 受限则回退内置纯 Go BM25 倒排索引以坚持零 CGO。
