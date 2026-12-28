# GPU 等锁耗时剥离出战役墙钟与 GPU 预算

状态：已交付　日期：2026-12-28　时间预算：1 个会话

## 问题

共享显卡上外部进程持有 `gpu-*.lock` 时，当前 `LockSlot` 等待时间被一并计入提交的 `gpu_ms`、战役墙钟 `WallMillis` 以及启动器静态 `WithDeadlineCause` 墙钟死线。实测 `winHome` 单场实验曾因此阻塞 `396–475s` 并提前耗尽预算。

## 目标

1. 在 `internal/proc` 唯一锁入口精准统计每次非重入 GPU 锁等待毫秒数，经 context 累加回传。
2. 在 `internal/store` `campaign_submissions`（Schema v16）新增 `gpu_lock_wait_ms`，并在 `scheduler_jobs` 独立计量非 submission 路径的等锁耗时。
3. 在 `GetCampaignUsage`、`Ledger.evalOne` 与 `agentLauncher.run` 中扣除 `gpu_lock_wait_ms`，使等锁时间不再扣减净墙钟和净 GPU 预算。
4. 保持只读旧账本（如 25 份历史库）零迁移兼容。

## 非目标

- 不改变跨进程 `flock` 互斥语义与重试逻辑。
- 不改动 `confirm` 复测确认判据或官方适配器评分口径。
- 不重建或修改历史旧账本文件。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：`internal/proc` → `internal/store` → `internal/campaign` → `internal/scheduler` → `internal/search` → `cmd/kernel-agent-rsi`（不改动 `internal/gateway`）。
- `SchemaVersion` 升至 `16`，迁移函数 `migrateToV16` 幂等且仅追加列；`OpenReadOnly` 遇到缺少 `gpu_lock_wait_ms` 的旧库必须按 `0` 读取。
- 所有新增导出的函数、常量和字段必须从 `cmd/*/main()` 可达且有生产读写闭环（过 `C8`、`C9`、`C12`、`C13`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `proc.WithLockWaitTracker` 中链式累加等锁耗时 | 收口在唯一锁原语 `LockSlot`，覆盖提交、预热、消融与扫描全部路径 | 在每个 `LockDevice` 调用方手工计时：易漏路径且统计口径不一致 |
| 非 submission 等锁记入 `scheduler_jobs` 的 `gpu-lock-wait-meter` 槽位 | 复用已有表结构，与 `sweep-gpu-meter` 一致，无需新增表 | 新建 `gpu_lock_waits` 表：增加迁移与 `C8` 表闭环成本 |
| 启动器用净墙钟动态看门狗替代静态 `WithDeadlineCause` | 等锁期间实时顺延死线，避免外部占卡误杀活跃会话 | 仅在会话结束时扣除：会话仍会在等锁中途被静态死线中断 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `proc` 锁等待追踪器 | P2 Schema v16 与迁移 | P3 `evalOne`/扫描净扣减与动态死线 | P4 `OpenReadOnly` 缺列回退 |
|---|---|---|---|---|
| 1 精准统计等锁 | X | | | |
| 2 账本独立字段 | X | X | | |
| 3 净预算扣除 | X | X | X | |
| 4 旧库只读兼容 | | X | | X |

## 验收标准

1. 当外部进程持有 `gpu-*.lock` 阻塞一次提交时，系统把等待毫秒数写入 `campaign_submissions.gpu_lock_wait_ms` 并跨连接重开 DB 读回相同值，同时 `gpu_ms` 仅计净执行耗时。验证：`internal/store` 与 `internal/search` 跨连接单测。
2. 当 `GetCampaignUsage` 汇总含 `gpu_lock_wait_ms` 的提交及 `scheduler_jobs` 等锁记录时，`GPULockWaitMillis` 等于总和且 `WallMillis` 等于原始墙钟跨度减去 `GPULockWaitMillis`（下界为 0）。验证：`internal/store` 单测。
3. 当 `OpenReadOnly` 打开缺少 `gpu_lock_wait_ms` 列的旧版本 DB 时，读取提交和汇总不报错且 `GPULockWaitMillis` 返回 `0`。验证：`internal/store` `legacy_readonly_test.go`。
4. 当 `agentLauncher.run` 执行时，`MaxWallMillis` 仅在扣除 `GPULockWaitMillis` 后的净墙钟达到上限时触发 `errCampaignWallBudget`。验证：`cmd/kernel-agent-rsi` 启动器单测与全量 `make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `internal/proc` 追踪器与 `internal/store` Schema v16 迁移与兼容 | 2、3 |
| M2 | `internal/campaign`、`internal/search` 与 `cmd/kernel-agent-rsi` 净扣减与透出 | 1、4 |
| M3 | 新增单测、全量 `make test && make test-race && make check` | 1–4 |

## 待决定

- 无（已于 2026-12-28 拍板：等锁时间移出战役墙钟和 GPU 预算，新增账本字段 `gpu_lock_wait_ms` 单独记录）。
