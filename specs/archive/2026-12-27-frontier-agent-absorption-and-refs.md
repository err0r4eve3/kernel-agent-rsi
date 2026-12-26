# 吸收六大前沿算子优化框架机制并补齐全局参考文献溯源留档

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

仓库此前将多轮前沿调研置于被 Git 忽略的 `scratch/`，Git 内缺少统一的参考文献总账（`.bib` + 模块映射台账）；同时尚未系统吸收 `SwizzlePerf`、`STARK`、`TritonForge`、`KernelFalcon`、`AutoKernel`、`CUDA Agent` 六项 2025–2026 框架的关键工程机制。

## 目标

1. 在 Git 跟踪目录建立 `docs/references.bib` 与 `docs/references.md`（经 `citation-check` 核验），补齐 `kb/curated/NOTICE.md` 与文档导航，并新增 `SwizzlePerf` 策展知识卡（通过 `KL01–KL08`）。
2. 在 `L0` 实现 `ArchSpec.num_l2_partitions` 分簇 L2 空间 Swizzling 处方（Go/Rust `C17b` 双向对齐）、`internal/codeslice.GroundHotspots` 源码行跨度锚定，以及 `internal/memory.ExportRLVR` 里程碑门控与步长折扣奖励。
3. 在 `L1/L3` 实现从 Chrome Trace / Kineto 原始 `traceEvents` 直转 Amdahl 排名与配额分配（接入 `bench` 与 `mcp`）、`CampaignNextView.GroundedSpans` 接线与 `CheckEarlyWin` 并行早胜收敛判定。
4. 在 `L4` 接入 `bench amdahl --total-budget`、`memory export-rlvr --reward-schedule`、`campaign run --early-win-roofline-pct` 与快照行跨度展示，并通过独立审查与全量门禁后归档推送。

## 非目标

- 不引入在线 LLM 裁判模型、外部 RL 训练框架或 Python 控制面脚本（保持零 Python 控制面）。
- 不修改 `internal/store` 的 SQLite 表结构（`SchemaVersion` 不变）。
- 不改动 `skills/kernel-agent-rsi/SKILL.md` 写入具体芯片/ISA 细节。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：持久化归属 `internal/store`，工具面归属 `internal/tools` / `internal/mcp`，子进程隔离归属 `internal/proc`，静态校验与 IPC 归属 `crates/karsi-core` 与 `internal/verify`，LLM 出站归属 `internal/gateway`，资源调度归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态构建、`A1–A8`、`C1–C18`（含 `C9` 可达性、`C16` MCP 参数双向对齐、`C17b` `ArchSpec` 双向对齐、`C18` KB/SKILL/Enforcers 门禁）。
- `docs/references.bib` 仅录入经 `search_web` 或 `check_citations.py` 核实的真实 arXiv/DOI/GitHub 标识，严禁猜测或拼接编号。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 用 `docs/references.bib` + `docs/references.md` 统一留档 | 摆脱 `scratch/` 被 `.git/info/exclude` 忽略导致引用散失的问题 | 继续放在 `scratch/`：不随仓库提交且无法在 CI/新会话追溯 |
| 分簇 L2 Swizzling 通过 `ArchSpec.num_l2_partitions` 定量计算 | 与既有 `C17b` Go/Rust `ArchSpec` 双向对齐机制一致 | 硬编码芯片型号分支：违背架构与数据解耦原则 |
| `GroundHotspots` 与 `CheckEarlyWin` 保持纯确定性 | 零额外 LLM 调用延迟，直接服务冻结弱模型首轮精准编辑与并行止损 | 新增自由群聊多角色 Agent：增加慢模型延迟与幻觉级联风险 |
| `ExportRLVR` 新增可选 `milestone` 模式，默认保留 `linear` | 兼容既有测试与导出语义，同时支持 `CUDA Agent` 风格防作弊奖励 | 强行替换默认 `rewardFor`：破坏既有导出契约 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 全局文献台账与 SwizzlePerf KB 卡 | P2 `L0` L2 Swizzle、行锚定与里程碑 RLVR | P3 `L1/L3` Trace→Amdahl、战役锚定与早胜收敛 | P4 `L4` CLI 接线与全门禁验收 |
|---|---|---|---|---|
| 1 文献总账与 KB 卡 | X | | | |
| 2 L0 拓扑处方、锚定与 RLVR | X | X | | |
| 3 L1/L3 拆单预算与战役接线 | X | X | X | |
| 4 L4 CLI 接线与全门禁验收 | X | X | X | X |

## 验收标准

1. 当运行 `citation-check` 与 `./bin/kernel-agent-rsi lint kb kb/` 时，`docs/references.bib` 关键条目完成核验记录且全部 KB 卡片（含新增 `SwizzlePerf` 卡）零 Error 零 Warning。验证：`python3 ~/.agents/skills/citation-check/scripts/check_citations.py docs/references.bib --json ...` 与 `./bin/kernel-agent-rsi lint kb kb/`。
2. 当运行 Rust `profiler` 单测及 Go `codeslice`/`memory` 单测时，多分区 L2（如 `num_l2_partitions=8`）输出定量 XCD 重映射与 `GROUP_SIZE_M` 处方，`GroundHotspots` 锚定精确 1-based 行跨度并跳过受保护区，`ExportRLVR` 正确计算 `milestone` 阶段与步长折扣。验证：`cargo test --workspace && go test ./internal/codeslice/... ./internal/memory/...`。
3. 当向 `bench.LoadAmdahlOps` 与 MCP `amdahl_rank` 传入 Kineto `traceEvents` JSON 及 `total_budget` 时，系统聚合算子耗时并分配配额；`CampaignNextView` 输出 `grounded_spans`；`CheckEarlyWin` 仅在全 case 无退化且达标时返回 `Reached=true`。验证：`go test ./internal/profiler/... ./internal/bench/... ./internal/mcp/... ./internal/search/...`。
4. 当运行全量构建、竞态测试、架构与边界门禁时全部通过。验证：`make build && make test && make test-race && make check`。

## 待决定

- 无（按默认值执行）。
