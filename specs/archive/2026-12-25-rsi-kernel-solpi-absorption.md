# RSI-Kernel 父策略继承与 SoL-Pi 融合/模型切换机制吸收

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 2 小时）

## 问题

对照 `RSI-Kernel`（arXiv:2612.33075v1）与 `NVlabs/SoL-Pi` v2，`origin/main`（`40618bf`）及 `long1800_r1` 实测存在四处缺口：（1）`internal/rsi/dream.go` 丢弃 `liveNotes` 执行根重写，单算子新经验会洗掉跨算子父先验，且缺 `Proposal/Diagnosis/Switching` 三槽条件规则；（2）`campaign_submit` 需 `Edit` 与提交两轮请求，多一次完整前缀重放；（3）`internal/gateway` 缺基于战役状态的零 Judge 强弱模型切换，且并行工作区缺工具返回捎带广播（`TeamDelta`）；（4）`campaign run` 缺 `cacheWriteReadRatio` 经济性会话轮换与分桶并行工作区支持。

## 目标

1. 在 `L1`（`internal/rsi`、`internal/harness`）实现 24KB 定容父策略继承 `Dream`（合并 `liveNotes` 并保留跨算子先验）与 `Proposal/Diagnosis/Switching` 条件搜索规则（含额外 launch 与扫描开销定价）。
2. 在 `L1/L2`（`internal/tools`、`internal/gateway`）为 `campaign_submit` 增加可选内联 `edits`/`patch` 契约，并在 `internal/gateway` 实现基于 `RouteState` 的零 Judge 强弱模型请求重写与异构思考块剥离。
3. 在 `L3`（`internal/search`）实现 `CampaignService.Submit` 原子内联补丁融合评测（失败 0 配额不写脏文件）、跨工作区 `TeamDelta` 工具返回捎带广播与 `route_state.json` 落盘。
4. 在 `L4`（`cmd/kernel-agent-rsi`）实现 `--patch-file`、`gateway serve` 模型切换参数、`campaign run` 缓存经济性会话轮换与 `--workers` 分桶并行工作区，并通过全量门禁与 `winHome` 真机验证。

## 非目标

- 引入 `SoL-Pi Swarm` 的 Python 守护进程或 Node.js `Pi` 运行时依赖。
- 将内网诊断日志发往远端小模型做 `Evidence-Preserving Reducer` 摘要。
- 修改 `internal/store/schema.sql` 的 SQLite 表结构或跑超过 `300s` 的未授权长实验。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：存储归属 `internal/store`，探针归属 `internal/probe`，子进程隔离归属 `internal/proc`，工具面归属 `internal/tools` 与 `internal/mcp`，出站 LLM HTTP 网关归属 `internal/gateway`，跨进程调度锁归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译（允许纯 Go `modernc.org/sqlite`）、零 Python 控制面、`C9` 零孤儿导出、`C10` 聚焦 MCP 工具可达与 `C12` 主入口 `SurfaceSpec` 消费闭环。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `DeterministicSynthesizer` 读取 `liveNotes` 按 24KB 定容合并父笔记与三槽条件规则 | 保留跨算子结构先验并防止多代膨胀，对齐 `RSI-Kernel` RQ3 父继承协议 | 继续忽略 `liveNotes` 全量重写：窄算子批次会抹除既有跨算子规则 |
| `campaign_submit` 内联 `edits`/`patch` 复用 `internal/patch` 原子应用并在失败时 0 配额拒绝 | 单轮工具调用完成改核+T0+评测，省去每候选一轮前缀重放 | 新增独立 MCP 工具：破坏 `tool_defs_test.go` 聚焦工具集计数契约 |
| `internal/gateway` 读取 `CampaignService` 落盘的 `route_state.json` 切换强弱模型 | 零额外 Judge 调用开销且无 `L2→L3` 逆向依赖 | 每 10 轮额外发 LLM Judge 请求：增加网关延迟与额外计费 Token |
| 跨工作区 `TeamDelta` 经 `<campaignDir>/team_inbox.json` 在 `campaign_submit` 返回捎带 | 零 SQLite schema 迁移，兼容 CLI `--print` 无主动推送通道限制 | 靠进程信号或改 SQLite 表：无法注入外部 CLI 会话上下文且需升 Schema |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L1` 父策略继承与三槽规则 | P2 `L1/L2` 补丁参数与网关模型切换 | P3 `L3` 原子补丁评测与捎带广播 | P4 `L4` 经济性续跑与分桶并行 |
|---|---|---|---|---|
| 1 外环父策略继承与条件规则 | X | | | |
| 2 工具补丁契约与网关模型切换 | | X | | |
| 3 原子补丁评测与跨工作区捎带广播 | X | X | X | |
| 4 经济性续跑、分桶并行与端到端验证 | X | X | X | X |

## 验收标准

1. 当 `Dream` 在已有跨算子 `liveNotes` 上仅输入新算子族 `episodes` 时，系统保留未触及父笔记、按新旧去重合并同族记录、产出 `Proposal/Diagnosis/Switching` 三槽条件规则且总字节 `<=24576`，同时默认提示面包含预处理 launch+扫描定价规则并通过 `ValidateSurface`。验证：`go test ./internal/rsi/... ./internal/harness/...`。
2. 当 `campaign_submit` 声明 `edits`/`patch` 参数且 `gateway.Gateway` 配置 `ModelSwitch` 时，MCP schema 保持既有工具集数量不变，网关在 `routine_repair` 状态将请求体 `model` 重写为 `FastModel`（剥离不兼容思考签名块）并在 `explore`/`plateau_escape` 路由至 `StrongModel`。验证：`go test ./internal/tools/... ./internal/mcp/... ./internal/gateway/...`。
3. 当 `CampaignService.Submit` 收到合法 `edits`/`patch` 时单次原子改核并评测，收到失配或括号失衡补丁时 0 配额报错且不破坏原文件；当多工作区交替提交产生新冠军或反策略时，另一工作区下次 `Submit` 返回 `next_state.team_delta` 并更新 `route_state.json`。验证：`go test -race ./internal/search/...`。
4. 当运行 `campaign submit --patch-file`、`campaign hook` 缓存经济性放行与 `campaign run --workers 2 --fast-model` 时，CLI 用法契约、本地 `make test && make test-race && make check`（含 `A1–A8`、`C1–C12`、`leak-check`）及 `winHome` RX 7900 XTX（`<=300s`）内联补丁融合真机评测全部零失败通过。验证：`make test && make test-race && make check` 与 `winHome` 真机 `campaign submit --patch-file` 实测。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：`internal/rsi/dream.go` 父继承定容合成与 `internal/harness` 条件规则 | 1 |
| M2 | P2：`internal/tools` 内联补丁 schema 与 `internal/gateway` 状态驱动 Model Switch | 2 |
| M3 | P3：`internal/search` 原子补丁融合评测、`TeamDelta` 捎带广播与 `route_state.json` | 3 |
| M4 | P4：`cmd/kernel-agent-rsi` 经济性续跑/分桶并行、全量门禁、`winHome` 真机验证、独立审查与归档推送 | 1–4 |

## 待决定

- 无（按默认值执行）。
