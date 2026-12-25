# 跨平台三级 Profiler 瀑布降级与三点触发热点引导

状态：已交付　日期：2026-12-26　时间预算：1 个会话（估计 1.5–2 小时）

## 问题

`origin/main`（`832d42c`）虽具备四后端解析器与三级就绪探针，但实战 `campaign run` 存在三处断层：(1) `runProfileLocked` 在默认 `auto` 下只跑常驻静态资源或裸 `profile_cmd`，不按 `DetectProfilerReadiness` 自动挂载宿主机 `ncu`/`mcProfiler`/`rocprofv3`，且无 PMU 权限容器或 WSL2 下不会自动降级拼合时间线子核耗时占比与 Lowered-IR（`ptxas`/`dlink-asm`/`amdgcn`）诊断；(2) `CmdAdapterSpec` 与 C600 双适配器缺 `profile_cmd`，Atrex/FlashInfer `profile` 未拆解多子核耗时热点与落盘 IR；(3) 战役仅在开局与正向增益时被动采样，缺最慢物理桶选例、停滞自动采样与 `campaign_submit(profile=true)` 按需热点诊断。

## 目标

1. 在 `L0/L1`（`internal/probe`、`internal/adapter`、`internal/profiler`、`internal/tools`）补齐平台匹配的候选 Profiler 排序、`CmdAdapterSpec.ProfileCmd` 封存与继承契约、`PMU -> Tracer -> Compiler/Lowered-IR` 三级瀑布降级合成器及 `campaign_submit` 按需画像参数。
2. 在三平台适配器（`examples/maca_adapter`、`examples/atrex_triton_adapter`、`examples/flashinfer_trace_adapter`）落地多子核 GPU 耗时占比热点拆解与编译期 Lowered-IR（`dlink-asm`/`amdgcn`/`ptx`/`ttgir`）向 `{cache_dir}` 落盘，并为 C600 双 `adapter-spec` 接入 `profile_cmd`。
3. 在 `L3/L1`（`internal/search`、`internal/harness`）实现最慢/最高余量物理桶优先选例、“开局基线 + 新 `score` 冠军换代 + 连续停滞/按需点名”三点触发采样节奏，以及回执/提示面的热点漂移锚定。
4. 在 `L4`（`cmd/kernel-agent-rsi`）打通 `campaign submit --profile` CLI 参数、首轮快照基线热点直出与全套架构/真机（`winHome` RX 7900 XTX `<=300s`）验收。

## 非目标

- 在离线包中捆绑闭源厂商二进制（`ncu`/`mcProfiler`/`rocprofv3` 由宿主机提供并自动探测）。
- 每轮常规 `quick` 提交无条件重跑重型多趟硬件 PMU（常规轮保持常驻/编译期低延迟反馈）。
- 修改 `internal/store/schema.sql` 表结构或新增额外 `campaign_*` MCP 顶层工具名。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：环境与二进制探测归属 `internal/probe`，PGID 子进程隔离归属 `internal/proc`，SQLite 持久化归属 `internal/store`，工具 Schema 归属 `internal/tools`，出站 LLM 网关归属 `internal/gateway`，GPU/Profile 槽位排他调度与收据归属 `internal/scheduler`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面、`MCP tools/list` 聚焦工具数恒定（`8 + len(focusedTools)`）及 `A1–A8`/`C1–C15` 门禁全绿。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 采用“开局 + 换冠 + 停滞/按需”三点触发而非每轮 `quick` 全采 PMU | 多趟 PMU 单次耗 15–60s，三点触发兼顾热点漂移重定位与 `300s` 内候选吞吐 | 每轮 `quick` 跑 PMU：`300s` 预算仅能评测 3–4 个候选 |
| `auto` 模式按 `PMU -> Tracer -> Adapter 子核占比 + Lowered-IR` 瀑布拼合 | 兼顾特权宿主机精确计数器与无 `/dev/kfd` WSL2 / 无 `SYS_ADMIN` C600 容器必达热点 | 权限失败即返回空画像：受限容器后半程退化为盲搜 |
| 在 `campaign_submit` 扩展可选 `profile`/`profile_cases` 参数 | 单轮提交同时完成改核评测与慢例热点采样，且不破坏聚焦 MCP 工具计数契约 | 新增独立 `campaign_profile` 工具：多一次请求重放且打破 `tool_defs_test` |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0/L1` 探针排序、`ProfileCmd` 契约与瀑布合成 | P2 三平台适配器子核热点与 IR 落盘 | P3 `L3` 三点触发采样、慢桶选例与回执 | P4 `L4` CLI/快照接线与真机门禁验收 |
|---|---|---|---|---|
| 1 探针、契约与三级瀑布合成 | X | | | |
| 2 三平台适配器子核热点与 IR 落盘 | X | X | | |
| 3 三点触发采样与热点回执 | X | X | X | |
| 4 CLI/快照接线与真机验收 | X | X | X | X |

## 验收标准

1. 当在 CUDA/MACA/ROCm 环境（含非 `PATH` 标准厂商目录与 PMU 权限受限场景）调用 `DetectProfilerReadiness`、加载带 `profile_cmd` 的 `CmdAdapterSpec` 及运行 `profiler.RunCascade` 时，系统自动封存并解析 `profile_cmd`，按 `PMU -> Tracer -> Static Lowered-IR` 逐级降级并拼合热点子核占比、瓶颈分类与寄存器/等待距离诊断。验证：`go test ./internal/probe/... ./internal/adapter/... ./internal/profiler/... ./internal/tools/...`。
2. 当对 C600 Dense/MoE、Atrex 与 FlashInfer 适配器执行 `profile` 子命令时，三套适配器均输出各子核 GPU 耗时占比热点摘要并将编译期 Lowered-IR（`dlink-asm`/`amdgcn`/`ptx`/`ttgir`）落盘至 `--cache-dir`。验证：`make test-py`。
3. 当战役在 `auto` 画像下经历开局基线、新 `score` 冠军晋升、连续停滞（`>=StagnationPivotTurns`）或 `campaign_submit(profile=true)` 时，系统优先挑选最慢/最高余量 case 在 `scheduler` `ResourceProfile` 锁内采集热点画像，写入 `SubmissionReply.Profile` 与 `NextState` 且 MCP 聚焦工具数不变。验证：`go test -race ./internal/search/... ./internal/mcp/... ./internal/harness/...`。
4. 当运行 `campaign submit --profile`、`campaign run` 首轮快照构建、本地全量门禁及 `winHome` RX 7900 XTX（`<=300s`）真机冒烟时，`make test && make test-race && make check` 全绿，且 WSL2 真机自动降级输出真实多子核耗时热点与 `.amdgcn` ISA 资源诊断。验证：`make test && make test-race && make check` 与 `winHome` RX 7900 XTX 实测。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：`internal/probe` 平台后端排序、`CmdAdapterSpec.ProfileCmd`、`internal/profiler` 瀑布降级与 `CampaignSubmitArgs` | 1 |
| M2 | P2：C600 Dense/MoE、Atrex、FlashInfer 适配器多子核 GPU 热点占比拆解与 Lowered-IR 落盘 | 2 |
| M3 | P3：`internal/search` 慢桶选例、三点触发采样节奏、热点回执与 `live_surface` 引导 | 3 |
| M4 | P4：`cmd/kernel-agent-rsi` CLI/首轮快照接线、全量门禁、`winHome` 真机验收、独立审查与归档推送 | 1–4 |

## 待决定

- 无（按默认值执行）。
