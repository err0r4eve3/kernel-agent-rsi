# 跨层散落实现收敛与契约门禁加固

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

`fix/field-and-tool-wiring` 已收口大部分断裂，但全仓扫描仍检出剩余跨层散落点与 3 处正确性隐患：Go↔Rust `TaskGraphSpec` 漏 `inter_worker_handoff_us`（`C17b` 只查 `ArchSpec`）、`TryLockFile` 不区分锁占用与打开失败、`undecided` 与 `ratchet_pool.json` 路径重复定义、`ThrottleActive`/`CanonicalCodeHash`/`maxInt` 留有二传手包装、`campaign_service.go` 留有手写倍数换算、`IngestMemoryStore` 忽略记录自带 `MetaArch`、影子战役启动失败仍被计为 0 分。

## 目标

1. 在 `L0` 补齐 `internal/verify.TaskGraphSpec.InterWorkerHandoffUs`、`internal/proc.ErrLockHeld`、`internal/memory.IsUndecidedVerdict` 与 `internal/store` 文件名常量及路径函数。
2. 在 `L1/L3` 删除二传手包装并修复 `campaign_service.go` 倍数换算、`IngestMemoryStore` 硬件名保留与影子战役启动失败拒计 0 分。
3. 在 `L4` 与门禁层区分会话锁错误类型、用 `store.CampaignsDBFile`、并将 `C17b` 升级为全部共享 Go↔Rust IPC 结构体双向对齐。
4. 安全清理已合并旧 worktree 并通过全量构建、单测、竞态测试与 `arch_lint`/`real_boundary_audit` 门禁。

## 非目标

- 不修改 SQLite Schema（保持 Schema 14 不变）。
- 不新增 `cmd/` CLI flag（严格守卫 320 上限），不增加 MCP 工具。
- 不删除有领先提交的 `karsi-colab-helium-wt` 与 `karsi-c600-fixes-wt`。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：架构识别归 `internal/verify`，延迟降幅与倍数换算归 `internal/memory`，锁与原子写归 `internal/proc`，路径常量与持久化归 `internal/store`，工具面归 `internal/tools`，调度预检归 `internal/scheduler`（本次不改）。
- 保持 `CGO_ENABLED=0` 静态构建、`A1–A9` 与 `C1–C18`，且文档/技能与 CLI 子进程参数字符串一致。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `C17b` 升级为全共享 Go↔Rust 结构体双向比对 | 一次拦住除 `ArchSpec` 外的所有 IPC 字段漂移 | 只手工补 `TaskGraphSpec`：后续新增 IPC 结构体仍会悄悄漂移 |
| `TryLockFile` 仅在 `EWOULDBLOCK`/`EAGAIN` 包装 `ErrLockHeld` | 让调用方区分“已有启动器”与“目录只读/损坏” | 保持统一错误文案：只读目录会误导用户排查不存在的进程 |
| `IngestMemoryStore` 优先取 `ep.Metadata[memory.MetaArch]` | 防止混合记忆库入库时 AMD 经验被标成 CUDA 污染召回 | 只用命令行 `--arch`：多卡共享记忆库必串台 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 单一真源补齐 | P2 `L1/L3` 包装清理与修复 | P3 `L4` 错误区分与 `C17b` | P4 Worktree 清理与全门禁 |
|---|---|---|---|---|
| 1 `L0` 真源与常量 | X | | | |
| 2 `L1/L3` 清理与修复 | X | X | | |
| 3 `L4` 与全结构体 `C17b` | X | X | X | |
| 4 清理与全量验收 | X | X | X | X |

## 验收标准

1. 当运行 `go test ./internal/verify ./internal/proc ./internal/memory ./internal/kb` 时，`TaskGraphSpec.InterWorkerHandoffUs` 序列化不丢字段，`ErrLockHeld` 准确区分锁占用与打开失败，`IsUndecidedVerdict` 覆盖全部未决 verdict。验证：`CGO_ENABLED=0 go test ./internal/verify ./internal/proc ./internal/memory ./internal/kb`。
2. 当同一记忆库含 `gfx1100` 与 `sm_89` 两条记录并入库时，读回的轨迹与慢快对各自保留原架构且能按各自架构召回；当影子战役代理不存在时，评估器返回错误而非 0 分。验证：`CGO_ENABLED=0 go test ./internal/datarsi ./internal/harness ./internal/search`。
3. 当运行真实 CLI 进程与 `real_boundary_audit.sh --selftest` 时，只读会话目录不误报 `another launcher already runs`，且 `C17b` 负样例（`TaskGraphSpec` 缺字段）必败。验证：`CGO_ENABLED=0 go test ./cmd/kernel-agent-rsi && ./scripts/real_boundary_audit.sh --selftest`。
4. 当运行 `make build && make test && make test-race && make check` 时，全部单测、竞态测试、文档命令与门禁零失败通过。验证：`make build && make test && make test-race && make check`。

## 待决定

- 已定：全部按推荐默认值执行。
