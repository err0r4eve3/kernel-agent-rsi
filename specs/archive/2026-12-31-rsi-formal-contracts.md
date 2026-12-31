# RSI 适用域谓词化与算子契约确定性 CEGIS 闭环

状态：已交付　日期：2026-12-31　时间预算：2 个会话

## 问题

`internal/kb`、`internal/memory` 与 `internal/rsi` 的适用条件和禁入边界仅校验自由文本长度，靠 BM25 词面召回，实测出现高溢出漏召回消溢卡（`kbab3m-r2`）与跨算子负迁移（`fused_qkv_rope` `0.679x`）。同时算子契约（`karsi-op-contract/v1`）缺少免大模型确定性反例收缩：通过 `T1-micro` 却在全量正确性校验失败的坏核在未配置 `internal/gateway` 提取模型时无法自动沉淀进 `.karsi/contracts/<op>.json`。

## 目标

1. 在 `crates/karsi-core` 与 `L0` `internal/verify` 实现无量词有限域及整数区间谓词引擎（三值部分求值、空域检测、反向极性可满足冲突见证与双向 IPC 对齐）。
2. 在 `L0` `internal/kb` 与 `internal/memory` 解析卡片和笔记的 `when_guard`/`boundary_guard`/`action_key`，从源码与评测结果投影状态向量，在检索与路由时硬拦截不可满足条目并优先路由已蕴含条目。
3. 在 `L1` `internal/rsi`、`internal/datarsi` 与 `L3` `internal/search` 接入谓词化 `BehavioralRubric` 及入库门禁，拦截空域或同 `action_key` 可满足域相交的冲突卡片与记忆笔记。
4. 在 `L1` `internal/harness`（复用 `internal/proc` 子进程隔离与原子写）与 `L3` `internal/search` 实现算子契约确定性 CEGIS 二分收缩，将逃逸 `T1-micro` 的正确性失败自动极小化并通过零误报门禁写入 `.karsi/contracts/<op>.json`。

## 非目标

- 不扩展跨仓无契约 C++/Triton 通用静态抽象解释规则（`KP49`–`KP52`）。
- 不引入 CGO 或外部 SMT 求解器二进制依赖。
- 不做跨区间静态路由拼接（`synthesize`）完备性证明与 `Surface 1` 符号规则归纳（留作二期）。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角分层；不新增 CLI 子命令、可选 flag 或 `internal/tools` MCP 工具，`internal/store` SQLite `SchemaVersion` 不变。
- 未声明 `when_guard`/`boundary_guard` 的存量 `kb/` 卡片与 `.karsi/memory/` 笔记保持向后兼容，按源码与元数据自动推导基础 `arch`/`op_class` 守卫或按 `Consistent` 放行。
- 晋升入 `.karsi/contracts/<op>.json` 的 CEGIS `micro_cases` 必须对 `control` 与全部历史 `CONFIRMED` 冠军核零误报，且明确杀死触发逃逸的坏核。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `karsi-core` 用 DNF + 整数区间/有限集交集判定无量词谓词，并在 `internal/verify` 提供一致的纯 Go 快路径求值 | 保持 `CGO_ENABLED=0`、亚毫秒判定且无子进程冷启动瓶颈，Go↔Rust 双向契约测试锁死语义一致 | 引入 Z3/CGO：破坏静态单二进制构建与内网零依赖部署 |
| 三值部分求值区分 `Refuted`（硬拦截）、`Consistent`（可检索）与 `Entailed`（优先路由） | 首轮尚未测出 `n_spills` 时不误杀消溢卡，同时已知 `op_class` 不符时立即阻断跨算子负迁移 | 二值缺省为假：首轮缺少编译指标时会误拦所有条件技术卡 |
| 逃逸坏核先走 `internal/proc` 隔离的确定性二分维度与步长/极值收缩，再过零误报与必杀双门禁落盘 | 不依赖 `internal/gateway` 在线 LLM 即可在同场战役下一轮毫秒级拦截同类缺陷 | 仅靠战役结束调 LLM 猜脚本：无模型配置时失效且无法在同场即时生效 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `karsi-core`+`verify` 谓词核 | P2 `kb`+`memory` 状态投影与过滤 | P3 `rsi`+`datarsi` 冲突门禁与 Rubric | P4 `harness`+`search` 契约 CEGIS 闭环 |
|---|---|---|---|---|
| 1 无量词谓词与冲突求解核 | X | | | |
| 2 知识卡与记忆状态投影召回 | X | X | | |
| 3 入库冲突门禁与谓词 Rubric | X | X | X | |
| 4 算子契约确定性 CEGIS 闭环 | X | | | X |

## 验收标准

1. 当输入含整数区间、有限枚举与否定组合的谓词对时，`karsi-verify` 与 `internal/verify` 返回一致的三值求值、空域判定及冲突反例赋值，且 IPC 双向对齐。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml && go test -timeout 120s ./internal/verify/...`。
2. 当带 `when_guard`/`boundary_guard` 的卡片或笔记写入后跨进程按查询条件检索时，系统对 `op_class`/`n_spills` 不满足的状态零误召回、对已蕴含状态命中召回，且较仅按 `arch+family` 标签过滤的单变量消融基线显著降低跨算子误注入。验证：`go test -timeout 120s ./internal/kb/... ./internal/memory/... ./internal/search/...`。
3. 当 `Dream -> Gate` 或卡片蒸馏遇到自相矛盾守卫或同 `action_key` 反向极性且可满足域相交的候选时，系统拒绝入库并给出冲突见证赋值；合法分区互补候选正常入库并可跨进程读回。验证：`go test -timeout 120s ./internal/rsi/... ./internal/datarsi/...`。
4. 当候选核逃逸既有 `T1-micro` 而在 `T1` 或 `confirm` 因步长、尾块、极值或原地修改失败时，系统确定性二分收缩生成新 `micro_case` 原子写入 `.karsi/contracts/<op>.json`，对 `control` 与 `CONFIRMED` 冠军零误报，并在后续评测跨进程读回于 `T1-micro` 阶段直接命中拦截该坏核。验证：`go test -timeout 120s ./internal/harness/... ./internal/search/... && make check`。

## 待决定

- 一期范围与启动时机：已定：立即在独立 worktree 实现适用域谓词化与算子契约确定性 CEGIS 反例收缩闭环。
