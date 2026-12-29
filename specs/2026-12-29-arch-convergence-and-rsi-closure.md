# 架构收敛、审查修复与 RSI 闭环

状态：已确认　日期：2026-12-29　时间预算：1 个会话

## 问题

12-27 至 12-29 多次审查反复命中 6 类缺陷（12-29 的 18 条中有 14 条属已知类）。C20 台账仍把 `budget-accounting`、`absence-as-pass`、`divergent-copies` 标为 `manual`，运行时 `RunGate`、`EnforcerRegistry`、`ActiveContextRequest` 和 `verifier_rules.json` 存在漏接与双实现，导致“号称 RSI 了但同类问题仍在犯”。

## 目标

1. 根除 L0/Rust 物理边界与记忆/复盘校验中的 `absence-as-pass`、公式取整分叉及 `internal/store` 三层隔离漏检。
2. 收敛多入口配置拼装、重复筛选包装与废弃内环死代码，消除 CLI、MCP 与 Autotune 行为分裂。
3. 闭合候选提交单次读盘快照与全路径 GPU/Profile 毫秒级预算记账，消除二次读盘 TOCTOU、吞错及预算逃逸。
4. 打通运行时 RSI（统一 `RunDreamGateApply` 真棘轮淘汰、扩展规则挖掘、在线注入复发摩擦、默认同步 `enforcers.json`）与工程缺陷台账观测。
5. 升级 C20 类级门禁与属性测试覆盖全部 6 个复发缺陷类，清零多日复发类的 `manual` 豁免并裁剪已修基线。

## 非目标

- 清理 `docs/defect-baseline.txt` 中与本次 6 类收敛无关的历史 D1/D2 存量项。
- 重构 `internal/queue` 与 `internal/runner` 为全新的异步调度守护进程。
- 修改 SQLite `SchemaVersion` 或破坏已有 50 份旧实验账本兼容性。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：规范包 `internal/store`、`internal/scheduler`、`internal/proc`、`internal/tools`、`internal/verify`、`internal/memory` 职责唯一，不引入反向依赖或新 `.py`。
- 保持 `make test`、`make test-race`、`make check`（含 `arch_lint.sh` A1–A10、`real_boundary_audit.sh` C1–C20 及 `--selftest`、`leak-check`）全部通过。
- 非 holdout 模式（`HoldoutTask == ""`）与默认空值直通契约不变，既有知识库与战役回放测试零误滤；不删改既有 CLI flag 或 MCP 工具名，完成后反扫子进程参数与文档字符串，并在真实 CLI/MCP 进程验证端到端调用。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `origin/main` 上无损 rebase 合入 18 项修复 | 保全 `6ab5148`（Helium OOM/holdout）与 `c436f54`（`checked_div`） | 直接用旧工作树覆盖：会回退已上线修复 |
| 把 `AttentionWorkload` 取整、任务名、架构名校验下沉 `internal/verify` | 消除 Go/Rust 及多包公式分叉 | 继续各包复制粘贴：改一处漏两处 |
| 用单一构造函数加 `D4` 门禁收敛 `ScreenConfig` / `ActiveContextRequest` | 从结构上阻止新入口漏接字段 | 仅靠评审清单提醒：新入口必然复发 |
| 统一 `RunDreamGateApply` 并删除残废 `maybeDream` | 保留唯一加锁、带真实 `RatchetItems` 的演进路径 | 维护三份 Dream 逻辑：参数漏接反复发生 |
| C20 禁止跨两日复发类停留 `manual` 且禁带 `open` 标 `complete` | 把“必须有可执行检查”变成 CI 硬约束 | 继续允许 `why_manual` 永久豁免：同类照犯 |

## 设计矩阵

| 目标 \ 设计参数 | P1 Rust与L0闭环 | P2 单一构造与收敛 | P3 快照与预算记账 | P4 运行时RSI合流 | P5 C20与全六类门禁 |
|---|---|---|---|---|---|
| 1 消除 L0 跳检与隔离漏检 | X | | | | |
| 2 收敛多入口拼装与死代码 | X | X | | | |
| 3 闭合单次快照与毫秒预算 | X | X | X | | |
| 4 打通运行时 RSI 与台账 | X | X | | X | |
| 5 全六类可执行门禁与裁剪 | X | X | X | X | X |

## 验收标准

1. 当 `ML01`/`ML09`/`RL06` 收到空列表或缺失字段、空洞 `Excludes` 用例在 `no_memory` 对照臂被 `RunGate` 判为无效用例拒绝、`ByteFloor` 零字节或 `Roofline` 纯算力时，系统按契约报错或精确计算。验证：`karsi-verify selftest`、`go test ./internal/rsi ./internal/verify`。
2. 当奇数 `seq_kv` + `causal=true` 或随机 `AttentionWorkloadSpec` 经 Go `PhysicsSpecFromAttentionWorkload` 与 Rust `AttentionRoofline` 计算时，字节总数与读写分量精确一致。验证：`go test ./internal/verify -run TestPhysicsSpecMatchesRustAttentionRoofline`。
3. 当非 holdout 与 holdout 模式下调用 `AssembleActiveContext`、`QuerySlowFastPairsRanked`、`cmdRSIPlaybook`、`RunFlywheelCycle`、`RunAutotune` 时，三层隔离与 `CaseSpecs` 一致生效且无旁路。验证：`go test ./internal/store ./internal/search ./internal/harness`。
4. 当 `campaign_submit` 并发改写工作区、`AutoPromote` 失败、`ZeroGPUT0` 首次提交、`captureHotspotIfNeeded` 执行或 `sweep` 遇子秒配额与超限锁等待时，哈希不串、错误可见且 `GetCampaignUsage` 毫秒记账精确。验证：`go test ./internal/search -run 'TestBudgetAccounting|TestSingleReadSnapshot'`。
5. 当运行 `rsi enforcers`、`rsi retro` 与 `RunDreamGateApply` 时，自动同步默认规则、读取真实 `RatchetItems`、输出工程缺陷健康度并在 `campaign_next` 暴露复发 `structural` 摩擦。验证：`go test ./internal/rsi ./internal/datarsi ./internal/search`。
6. 当跑 `go run ./scripts --classes`、`make check`、`make test`、`make test-race`、子进程参数/文档字符串反扫及真实 CLI/MCP 进程端到端调用时，6 类全部非 `manual`、0 逃逸未修项、基线已修项清零且全部门禁通过。验证：`make check && make test && make test-race && go run ./scripts --classes && python3 -I ~/.agents/skills/lens/scripts/wiring_audit.py --repo .`。

## 待决定

- 无（按 `autonomous-delivery.md` 全程自主执行并提交推送）。
