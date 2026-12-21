# 架构说明（L0 → L4 严格下三角与六大规范面）

本仓库的控制面采用 Go（`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）+ Rust 确定性验证核（`crates/karsi-core`）。机器可读的单一契约位于 [arch-contract.json](arch-contract.json)。

## 分层依赖规则

下层禁止 import 上层，同层禁止成环：

```
L0: verify, patch, codeslice, kb, proc, store, memory, probe
L1: adapter, runner, profiler, funnel, brief, tools, evo, campaign, datarsi, rsi, harness, queue
L2: gateway, scheduler
L3: orchestrate, search, relay, mcp, bench
L4: cmd/kernel-agent-rsi, cmd/karsi-ctl, cmd/karsi-relay, cmd/karsi-rsi
```

## 六大规范面（Single Source of Truth）

| 领域 | 规范包 | 职责与约束 |
|---|---|---|
| 子进程隔离 | `internal/proc` | 统一 `Setpgid`、超时 `-pgid` `SIGKILL` 与输出采集（`RunIsolated` / `KillGroup`） |
| 持久化存储 | `internal/store` | 统一 SQLite v3（DSN `_pragma` 持久化 WAL/FK/busy_timeout），含战役、搜索图、Data RSI、`probe_events`、`scheduler_jobs` |
| 探针与遥测 | `internal/probe` | 统一 `Probe` / `Report` / `Registry`；收编 Host、GPU（`nvidia-smi`/`rocm-smi`/`mx-smi`）、Profiler、Endpoint 与 Liveness 探活 |
| 工具面 | `internal/tools` | 统一 `NewBuiltinRegistry`，供 `internal/orchestrate` 有界微循环与 `internal/mcp` 共用 |
| LLM 网关 | `internal/gateway` | `internal/` 唯一出站 LLM HTTP 入口：方言、400 剥离、复读熔断、并发信号量与退避重试 |
| 资源调度 | `internal/scheduler` | 统一 GPU/Profile/LLM 准入、槽位排他锁、自动 `probe.Registry.Preflight` 与作业收据落库 |

## 扩展新功能规则

1. 新增探针：实现 `internal/probe.Probe` 接口并注册到 `probe.Registry`，禁止在其他包直调 SMI 或直读 `/proc/meminfo`。
2. 新增调度逻辑：扩展 `internal/scheduler`，禁止绕过调度器直控 GPU 并发或直发 LLM HTTP。
3. 新增 SQLite 表：写入 `internal/store/schema.sql`（`STRICT`）并递增 `SchemaVersion`。
4. 新增工具：注册到 `internal/tools.NewBuiltinRegistry`，同步暴露给微循环与 MCP。
5. 新增 CLI 或 `internal/` 包：同步登记到 `docs/arch-contract.json` 与 `Makefile` `build` 目标。

## 机械门禁

- `./scripts/arch_lint.sh`（A1–A6）：校验下三角分层、单 HTTP 出口、单探针边界、统一 PGID 隔离、零孤岛包与 CLI 构建完整性。
- `./scripts/real_boundary_audit.sh`（C1–C5）：校验示例引用、T0 内核自检、核心验证 API 生产调用方、活跃 SPEC 一致性与架构 lint。
- `spec_lint.py` `check_arch_contract`：在编写 `specs/*.md` 当场校验设计矩阵、活跃规格上限、架构契约引用与规范包归属。
