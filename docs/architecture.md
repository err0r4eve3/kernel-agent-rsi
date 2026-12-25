# 架构说明（L0 → L4 严格下三角与六大规范面）

本仓库的控制面采用 Go（`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）+ Rust 确定性验证核（`crates/karsi-core`）。机器可读的单一契约位于 [arch-contract.json](arch-contract.json)。

## 分层依赖规则

下层禁止 import 上层，同层禁止成环：

```
L0: verify, patch, codeslice, kb, proc, store, memory, probe
L1: adapter, runner, profiler, funnel, brief, tools, evo, campaign, datarsi, rsi, harness, queue
L2: gateway, scheduler
L3: search, mcp, bench
L4: cmd/kernel-agent-rsi
```

## 六大规范面（Single Source of Truth）

| 领域 | 规范包 | 职责与约束 |
|---|---|---|
| 子进程隔离 | `internal/proc` | 统一 `Setpgid`、超时 `-pgid` `SIGKILL`、跨进程槽位 `flock`（`LockSlot`）与输出采集（`RunIsolated` / `KillGroup`） |
| 持久化存储 | `internal/store` | 统一 SQLite Schema 11（DSN `_pragma` 持久化 WAL/FK/busy_timeout）与运行时根路径解析（`.karsi/` / `KARSI_ROOT`） |
| 探针与遥测 | `internal/probe` | 统一 `Probe` / `Report` / `Registry`；收编 Host、GPU（`nvidia-smi`/`rocm-smi`/`mx-smi`）、Profiler、Endpoint 与 Liveness 探活 |
| 工具面 | `internal/tools` | 统一 `NewBuiltinRegistry` 与 `RegisterCampaignTools`，供 `internal/mcp` 与 CLI 共用 |
| LLM 网关 | `internal/gateway` | `internal/` 唯一出站 LLM HTTP 入口（供离线 `rsi distill` 与 `gateway serve` 凭证代填网关使用） |
| 资源调度 | `internal/scheduler` | 统一跨进程 POSIX `flock` GPU/Profile 槽位锁、自动 `probe.Registry.Preflight` 与 `scheduler_jobs` 收据落库 |

## 战役服务：外部编码代理的入口

代理负责写内核；引擎负责选方向、评测、复测和记账。代理侧的说明见 [agent-protocol.md](agent-protocol.md)。

```mermaid
flowchart LR
  AG["编码代理<br/>Codex · Claude Code · 其他"] -->|MCP 或 CLI| OP["7 个战役操作<br/>internal/tools"]
  RUN["启动器<br/>campaign run"] -->|会话结束就换新会话| AG
  OP --> SV["CampaignService<br/>internal/search"]
  SV --> LG["账本与封存<br/>internal/campaign · internal/store"]
  LG -->|排队作业| Q["internal/queue"]
  Q -->|独立进程| W["campaign worker"]
  W --> F["漏斗与诊断<br/>internal/funnel · internal/adapter"]
  W -->|结论| LG
```

- 服务没有常驻进程。每次调用都从统一运行时根目录读状态，所以任何进程都能接着跑。
- worker 按开始时锁定的设置重建评测器，走纯确定性 `judgeCandidate`（历史冻结的 `internal/orchestrate`、`internal/relay` 与内置慢模型 `optimize` 循环已彻底移除）。
- `internal/tools` 只定义参数和 `CampaignOps` 接口，实现由 `internal/search` 提供，依赖方向保持 L0→L4。

统一运行时根目录默认是 `.karsi`，用 `KARSI_ROOT` 或 `--root` 改：

| 路径 | 内容 |
|---|---|
| `campaigns.db` | 设置、预算、提交、封存哈希、结论、经验与调度收据 |
| `<战役>/sources/` | 每个提交的只读副本，文件名是内容哈希 |
| `<战役>/state.json`、`eval/`、`queue/` | 搜索状态、评测产物、作业日志 |
| `<战役>/workloads.json`、`report.json` | 真实输入统计、最终报告 |
| `<战役>/sessions/` | 启动器的会话日志与 token 用量 |
| `memory/`、`rsi/`、`queue/` | 共用经验库、演化 T0 校验规则与作业队列 |

GPU 文件锁在运行时根目录之外，默认目录是 `/tmp/karsi-gpu-locks-<uid>`。显卡由整机共用，所以不同根目录的战役必须用同一组锁。多个容器共用一张卡时，把 `KARSI_GPU_LOCK_DIR` 指到它们都能看到的目录。

## 扩展新功能规则

1. 新增探针：实现 `internal/probe.Probe` 接口并注册到 `probe.Registry`，禁止在其他包直调 SMI 或直读 `/proc/meminfo`。
2. 新增调度逻辑：扩展 `internal/scheduler`，禁止绕过调度器直控 GPU 并发或直发 LLM HTTP。
3. 新增 SQLite 表：写入 `internal/store/schema.sql`（`STRICT`）并递增 `SchemaVersion`。
4. 新增工具：注册到 `internal/tools.NewBuiltinRegistry`，同步暴露给微循环与 MCP。
5. 新增 CLI 或 `internal/` 包：同步登记到 `docs/arch-contract.json` 与 `Makefile` `build` 目标。

## 机械门禁

- `./scripts/arch_lint.sh`（A1–A7）：校验下三角分层、单 HTTP 出口、单探针边界、统一 PGID 隔离、零孤岛包与 CLI 构建完整性。
- `./scripts/real_boundary_audit.sh`（C1–C7）：校验示例引用、T0 内核自检、核心验证 API 生产调用方、活跃 SPEC 一致性、架构 lint、配置消费与 `gofmt` 一致性。
- `spec_lint.py` `check_arch_contract`：在编写 `specs/*.md` 当场校验设计矩阵、活跃规格上限、架构契约引用与规范包归属。

## Run Lifecycle & Process Environment

- **Infrastructure faults**: a missing checker, a busy host, a failed control measurement, or a GPU lock error is never charged to the candidate. Setup faults (a missing program, a bad spec, an unusable lock directory) stop the run at once. For the others the run waits 5 s, 30 s, 2 min, and 5 min between attempts, then stops. A stopped run stays resumable.
- **LLM outages**: five consecutive failed calls of the LLM that writes candidates stop the run. A failing planner does not; direct executor steps replace the plan. A complete reply without a usable proposal does not count as an outage (`karsi-propose/v1` commands report it with exit status 65).
- **Resume (`--state-file`)**: the file is bound to the control source by hash. A run refuses to resume when a source file that it could build on cannot be read, and leaves the state file unchanged. A candidate whose source file was edited after the measurement is dropped.
- **Child processes**: every step runs in its own process group, which is killed when the step exits, times out, or loses its parent.

| Variable | Effect |
|---|---|
| `KARSI_ENV_PASSTHROUGH` | Comma-separated names of credential-like variables (`*_KEY`, `*_TOKEN`, `*_SECRET`, ...) that child processes may inherit. Evaluated kernels can read them. |
| `KARSI_JOB_ENV_PASSTHROUGH` | The same for local queue jobs, one level deep: a queued `optimize` gets its LLM key and still hides it from evaluated kernels. Set it for the process that starts the jobs. `job.log` names the withheld variables. |
| `KARSI_WORKER` | ID of the parallel agent that runs this command. `campaign run --workers N` sets it, so that each agent is credited only for what it read. |
| `KARSI_GPU_LOCK_DIR` | Directory of the per-device lock files. Default: `/tmp/karsi-gpu-locks-<uid>`. All runs that share a GPU must use the same directory. |
