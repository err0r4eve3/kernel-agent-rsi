# 架构说明（L0 → L4 严格下三角与核心规范层）

本仓库的控制层采用 Go（`CGO_ENABLED=0`，允许纯 Go `modernc.org/sqlite`）+ Rust 确定性验证核（`crates/karsi-core`）。机器可读的单一契约位于 [arch-contract.json](arch-contract.json)。

## 分层依赖规则

下层禁止 import 上层，同层禁止成环：

```
L0: verify, patch, codeslice, kb, proc, store, memory, probe
L1: scheduler, adapter, runner, profiler, funnel, evo, campaign, datarsi, rsi, harness, queue, synth
L2: gateway, tools
L3: search, mcp, bench, session
L4: cmd/kernel-agent-rsi
```

## 核心规范包（Single Source of Truth）

| 领域 | 规范包 | 职责与约束 |
|---|---|---|
| 子进程隔离 | `internal/proc` | 统一 `Setpgid`、超时 `-pgid` `SIGKILL`、跨进程槽位 `flock`（`LockSlot` / `LockSlotWithWaitLimit`）与输出采集（`RunIsolated` / `KillGroup`） |
| 持久化存储 | `internal/store` | 统一 SQLite Schema 17（DSN `_pragma` 持久化 WAL/FK/busy_timeout）与运行时根路径解析（`.karsi/` / `KARSI_ROOT`） |
| 探针与遥测 | `internal/probe` | 统一 `Probe` / `Report` / `Registry`；收编 Host、GPU（`nvidia-smi`/`rocm-smi`/`mx-smi`）、Profiler、Endpoint 与 Liveness 探活 |
| 资源调度 | `internal/scheduler` | L1 统一跨进程 POSIX `flock` GPU/Profile 槽位锁、内置锁等待追踪与 `LockTimeout`、自动 `probe.Registry.Preflight`、`RunExclusiveBatch` 与 `scheduler_jobs` 收据落库 |
| 评测传输与合成 | `internal/adapter` · `internal/synth` | `adapter.Transport` 统一 `single`/`multi`/`resident` 传输；`internal/synth` 统一 Python/Triton 与 C/CUDA/HIP/MACA 静态单调桶路由合成 |
| 统一工具层 | `internal/tools` | L2 统一 `NewBuiltinRegistry`（14 个验证/诊断/记忆/知识工具）、`RegisterCampaignTools`（8 个战役操作）、`ArtifactResolver` 与 `CampaignScope.ApplyToScreenConfig`，供 `internal/mcp` 与 CLI 共用 |
| LLM 网关 | `internal/gateway` | `internal/` 唯一出站 LLM HTTP 入口（供离线 `rsi distill` 与会话内回环切模代理使用） |
| 活体会话运行时 | `internal/session` | L3 统一代理会话循环、多桶分片 Worker、Multi-Start 锦标赛、经济软轮转、工作区沙箱 Hook 与 KV 缓存前缀对齐快照 |

## 战役服务：外部编码代理的入口

代理负责写内核；引擎负责选方向、评测、复测和记账。代理侧的说明见 [agent-protocol.md](agent-protocol.md)。

```mermaid
flowchart LR
  AG["编码代理<br/>Codex · Claude Code · 其他"] -->|MCP 或 CLI| OP["22 个统一工具<br/>internal/tools"]
  RUN["会话运行时<br/>internal/session"] -->|轮转与分片调度| AG
  OP --> SV["CampaignService<br/>internal/search"]
  SV --> LG["账本与封存<br/>internal/campaign · internal/store"]
  LG -->|排队作业| Q["internal/queue"]
  Q -->|独立进程| W["campaign worker"]
  W --> F["统一调度与漏斗<br/>internal/scheduler · internal/funnel · internal/adapter"]
  W -->|结论| LG
```

- 服务没有常驻进程。每次调用都从统一运行时根目录读状态，所以任何进程都能接着跑。
- worker 按开始时锁定的设置重建评测器，走纯确定性 `judgeCandidate`（历史冻结的 `internal/orchestrate`、`internal/relay` 与内置慢模型 `optimize` 循环已彻底移除）。
- `internal/tools`（L2）承载全部 22 个工具参数与处理器契约，`CampaignOps` 由 `internal/search`（L3）实现，`internal/mcp`（L3）仅做 JSON-RPC stdio 传输与根目录约束，依赖方向严格保持 L0→L4。

统一运行时根目录默认是 `.karsi`（100% 本地运行时状态，不进 Git），用 `KARSI_ROOT` 或 `--root` 改，由 `internal/store/paths.go` 单一注册表按五域划分：

| 域 | 运行时路径（`.karsi/`） | Git 跟踪契约真源 | 内容 |
|---|---|---|---|
| 记录 | `campaigns.db`、`<战役>/`、`dataset/` | `docs/dataset-catalog.json` | SQLite 交易账本、提交封存快照、跨实验四层归集语料与三轨基准 |
| 记忆与硬件 | `memory/`、`hardware/` | `kb/`（含 `evidence.jsonl`）、`hardware/profiles/` | L2→L1→L0 溯源记忆、本机私有硬件实测画像、静态知识卡与公开硬件画像 |
| 微反例契约 | `contracts/<op>.json` | `examples/*/contracts/*.json` | 算子形式化前置条件与毫秒级 `T1-micro` 反例套件（`karsi-op-contract/v1`） |
| 索引 | `index/memory/`、`dataset/CATALOG.json` | `docs/arch-contract.json`、`docs/defect-classes.json` | 集中管理可删可重建的 BM25 倒排缓存（`gc` 一键重建）与受控清单索引 |
| Lint 与演化 | `rsi/{verifier_rules,enforcers,ratchet_*}.json`、`queue/` | `crates/karsi-core/src/lint/`、`hardware/policies/`、`scripts/` | 静态机械 Linter、硬件预检策略、动态演化 T0 规则（战役启动时，还从全部公开数据集推出本后端不认识的 API 名，与共享规则一起封存进战役目录）、执行者表与作业队列 |

GPU 文件锁在运行时根目录之外，默认目录是 `/tmp/karsi-gpu-locks-<uid>`。显卡由整机共用，所以不同根目录的战役必须用同一组锁。多个容器共用一张卡时，把 `KARSI_GPU_LOCK_DIR` 指到它们都能看到的目录。

## 扩展新功能规则

1. 新增探针：实现 `internal/probe.Probe` 接口并注册到 `probe.Registry`，禁止在其他包直调 SMI 或直读 `/proc/meminfo`。
2. 新增调度逻辑：扩展 `internal/scheduler`，禁止绕过调度器直控 GPU 并发或直发 LLM HTTP。
3. 新增 SQLite 表：写入 `internal/store/schema.sql`（`STRICT`）并递增 `SchemaVersion`。
4. 新增工具：注册到 `internal/tools.NewBuiltinRegistry`，同步暴露给微循环与 MCP。
5. 新增 CLI 或 `internal/` 包：同步登记到 `docs/arch-contract.json` 与 `Makefile` `build` 目标。

## 机械门禁

- `./scripts/arch_lint.sh`（A1–A10）：校验下三角分层、单 HTTP 出口、单探针边界、统一 PGID 隔离、统一文件锁与原子写、零孤岛包与 CLI 构建完整性。
- `./scripts/real_boundary_audit.sh`（C1–C21）：校验示例引用、T0 内核自检、核心验证 API 生产调用方、活跃 SPEC 一致性、架构 lint、配置消费、`gofmt`、审查缺陷类台账（C20）与五域存储拓扑及 `.karsi/` 纯运行时隔离（C21）。
- `spec_lint.py` `check_arch_contract`：在编写 `specs/*.md` 当场校验设计矩阵、活跃规格上限、架构契约引用与规范包归属。

## 参考文献与上游溯源

所有被本仓库吸收或对照的外部论文、开源框架与硬件依据统一记录在 [references.md](references.md)（机读 [references.bib](references.bib)）与 [kb/curated/NOTICE.md](../kb/curated/NOTICE.md)。

## Run Lifecycle & Process Environment

- **Infrastructure faults**: a missing checker, a busy host, a failed control measurement, or a GPU lock error is never charged to the candidate. Setup faults (a missing program, a bad spec, an unusable lock directory) stop the run at once. For the others the run waits 5 s, 30 s, 2 min, and 5 min between attempts, then stops. A stopped run stays resumable.
- **Preflight receipts**: `scheduler_jobs.preflight_status` is `pass` or `fail` after a host or GPU probe ran, and `none` when only a placeholder probe ran. `campaign audit` warns about `none`: nothing checked the machine before that job. Set `host_guard` or `monitor` in the campaign config to get real probes.
- **Resume (`state.json` in the campaign directory)**: the file is bound to the control source by hash. A run refuses to resume when a source file that it could build on cannot be read, and leaves the state file unchanged. A candidate whose source file was edited after the measurement is dropped.
- **Child processes**: every step runs in its own process group, which is killed when the step exits, times out, or loses its parent.

| Variable | Effect |
|---|---|
| `KARSI_ENV_PASSTHROUGH` | Comma-separated names of credential-like variables (`*_KEY`, `*_TOKEN`, `*_SECRET`, ...) that child processes may inherit. Evaluated kernels can read them. |
| `KARSI_JOB_ENV_PASSTHROUGH` | The same for local queue jobs, one level deep: a queued job gets its LLM key and still hides it from evaluated kernels. Set it for the process that starts the jobs. `job.log` names the withheld variables. |
| `KARSI_REMOTE_OP_TIMEOUT` | Limit for one ssh control command of a remote queue job (default `60s`). File transfers have no total limit; ssh keepalives end them when the link is dead. |
| `KARSI_WORKER` | ID of the parallel agent that runs this command. `campaign run --workers N` sets it, so that each agent is credited only for what it read. |
| `KARSI_GPU_LOCK_DIR` | Directory of the per-device lock files. Default: `/tmp/karsi-gpu-locks-<uid>`. All runs that share a GPU must use the same directory. |
