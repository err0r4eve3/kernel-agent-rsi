# 战役时间与前缀缓存提效、分桶合成修复及三级 Profiler 门禁

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

49 份真机账本与 194 轮代理计量暴露四处损耗：`campaign_sweep(synthesize)` 混除冷态 T2 基线与热态 T1 路由耗时并受 15 us 以内微核计时量子抖动影响，漏掉 7 场 `+2.25%–29.11%` 分桶收益；多轮代理每步强制调 `campaign_next` 且缺开局工作区锚点，LLM 往返占总墙钟 `49%–62%`；终审 `confirm` 固定拉起 16 个冷 Python 进程重复算 `post_bench_replay` 参考解，使 `21 us` 微核战役耗达 `381–477 s`；`doctor`/`install.sh` 缺少三级 Profiler 探活与强制就绪门禁，且离线包 `MANIFEST.json` 漏计 `kb/curated/*.json`。

## 目标

1. 在 `internal/probe`、`doctor` 与 `install_codex_bundle.sh` 建立三级 Profiler 自动探活（厂商硬件 PMU、时间线 Tracer、编译器静态资源剖析）与 `--require-profiler` 硬门禁，并在 MCP 聚焦模式开放只读静态资源诊断工具。
2. 在双 Python 适配器与 `internal/funnel`、`internal/search` 消除终审 `confirm` 跨子进程重复计算 `post_bench_replay` 参考解，并对全形状一致 `>=2.0x` 大增益冠军启用 `4->8` 对保真序贯早停。
3. 修复 `campaign_sweep(synthesize)` 冷热路径混除、15 us 以内微核 3 点中位平滑与收尾 `QuotaExempt` 误早退，并在 `score` 出现偏科回退时输出互补形状与合成余量信号。
4. 在 `SubmissionReply` 内联增量 `next_state`、首屏下发按 `arch` 过滤的精简 KB 索引、预置工作区内核副本、隐藏受控会话多余的 `campaign_start` 以压缩静态前缀，并对齐离线包 `kb/curated/*.json` 精确计数。

## 非目标

- 在离线发布包内捆绑数 GB 闭源厂商 SDK（`ncu`/`mcProfiler`/`rocprofv3` 由宿主环境提供并由安装器自动发现软链）。
- 合并或删除 `cmd/karsi-{ctl,rsi,relay}` 多二进制目录结构（属并行草案 `specs/2026-12-25-unified-control-plane.md` 范围）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖：环境与工具链探测归属 `internal/probe`，工具 Schema 归属 `internal/tools`，子进程隔离归属 `internal/proc`，SQLite 持久化归属 `internal/store`，出站 LLM 网关归属 `internal/gateway`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面、`MCP tools/list` 跨重启字节级确定性，以及终审 `confirm` 的鲜种（`seed+1000003`）独立进程隔离契约。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 采用“三级 Profiler 就绪检查 + 按需 `--require-profiler` 硬门禁”而非捆绑厂商二进制 | 兼顾揭榜挂帅硬件剖析刚需与无 `SYS_ADMIN` 容器静态 `dlink-asm`/`ptxas` 降级 | 捆绑厂商工具或无条件阻断无 PMU 容器：体积膨胀且在受限容器无法启动战役 |
| 确定性流转内联进 `SubmissionReply`，诊断/KB/扫参保持信号驱动按需调用 | `m5` 真机同模型 `glm-5.3` 按需调用（`6.05x`）显著优于每轮强制扫参流水线（`2.04x`） | 每轮强制调用 `campaign_next`/`kb_get`/`sweep`：垫高未缓存前缀并打断结构改写 |
| 终审 `confirm` 首轮跑 4 对隔离进程，存在任一低于 2.0x 或不确定形状即补满 8 对 | 大增益核终审进程减半（`16->8`），微弱增益核保持原 8 对统计功效零损失 | 全局砍半为固定 4 对：降低低于 2.0x 边缘收益核的统计检验功效 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `internal/probe` + `internal/mcp` + `doctor`/`install.sh` Profiler 探活与静态诊断 | P2 `examples/*_adapter` + `internal/funnel` + `champion.go` 终审回放缓存与序贯早停 | P3 `campaign_sweep.go` + `python_router_synth.go` + `campaign_lifecycle.go` 同口径合成与偏科信号 | P4 `campaign_service.go` + `internal/tools` + `cmd_campaign_run.go` + `package_release.sh` 单调用增量、前缀瘦身与打包 |
|---|---|---|---|---|
| 1 三级 Profiler 探活与门禁 | X | | | |
| 2 终审回放缓存与序贯早停 | | X | | |
| 3 同口径分桶合成与偏科信号 | | | X | |
| 4 单调用增量、前缀瘦身与打包 | X | | X | X |

## 验收标准

1. 当运行 `kernel-agent-rsi doctor [--require-profiler]`、`./scripts/install_codex_bundle.sh` 及 MCP `tools/list` 时，系统输出三级 `profiler_readiness`（自动探测标准 SDK 路径，缺失硬件 PMU 且开启 `--require-profiler` 时返回非零退出码），且聚焦模式开放只读 `diag_resource_diff`/`diag_ptxas`。验证：`go test ./internal/probe/... ./internal/mcp/... ./cmd/kernel-agent-rsi/...`。
2. 当终审 `confirm` 评测全形状一致不低于 2.0x 增益候选或低于 2.0x 边缘候选，以及双适配器连续执行 `bench-multi` 时，大增益核在 4 对鲜种隔离进程完成确认、边缘核自动补满 8 对，且第 2 次起 `post_bench_replay` 复用磁盘参考输出。验证：`go test ./internal/funnel/... ./internal/search/... && make test-py`。
3. 当账本存在跨形状互补专家（含 15 us 以内量子抖动微核与含 `QuotaExempt` 记录的战役）或 `score` 发生局部赢 `>=5%` 的偏科回退时，`campaign_sweep(mode="synthesize")` 不被 T1 跨路径比值误拦、收尾自动合成正常触发，且 `SubmissionReply` 返回互补形状与合成余量。验证：`go test ./internal/search/...`。
4. 当运行 `campaign_start`/`campaign_next`/`campaign_submit`、`campaign run` 启动器及 `./scripts/package_release.sh --verify` 时，`SubmissionReply` 内联 `next_state`、首屏提供按 `arch` 过滤的 KB 索引、工作区自动预置基线副本、`--no-finish` 隐藏 `campaign_start` 且 `tools/list` 字节恒等，`MANIFEST.json` 精确计入全部 40 张知识卡并过全量门禁。验证：`make test && make test-race && make check && ./scripts/package_release.sh --verify`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1：`internal/probe` Profiler 三级探测、`doctor --require-profiler`、`install.sh` SDK 软链探测与 MCP 聚焦静态资源诊断 | 1 |
| M2 | P2：双 Python 适配器 `post_bench_replay` 磁盘参考缓存与 `confirm` `4->8` 对保真序贯早停 | 2 |
| M3 | P3：`campaign_sweep` 同路径合成判定、15 us 以内 3 点中位平滑、收尾 `QuotaExempt` 修复与偏科互补信号 | 3 |
| M4 | P4：`SubmissionReply` `next_state`、首屏 `arch` KB 索引、启动器预置副本、`--no-finish` 前缀瘦身与离线包精确计数 | 1–4 |

## 待决定

- 无（按默认值执行）。
