# 吸收 C600 Prefill-MoE（`metax_moe_agent_only`）静态护栏、知识卡与分层适配器

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 1.5 小时）

## 问题

`metax-moe-agent` 与 C600 Soft-FP8 Prefill-MoE 实测暴露出 `kernel-agent-rsi`（`896c50b`）的 4 处缺口：`crates/karsi-core/src/diag.rs` 将 `maca info : Used <N> MTregisters, <M> STregisters, <B> bytes shared mem` 误判进 `ptxas` 分支导致寄存器与共享内存丢失，且 `lint/kernel.rs` 缺 `mxcc` 双缓冲运行期下标、`arrive_gvmcnt(N>0)` 缺重排屏障与双参 `__launch_bounds__` 静态拦截；`kb/` 缺 Soft-FP8 MoE 双粒度对齐、`64 KiB Resident-A`、`Tail-Split` 与 `Paired-M64` 结构卡片；`internal/search` 与 `internal/brief` 对 MACA C++ 首屏缺少 `KP29–KP31` 红线及“诊断指标非优化目标”护栏；`examples/maca_adapter` 缺多 `.so` 角色级重编、`SOURCES.json` 指纹钉死与 Poisoned Graph 逐位校验 MoE 适配器。

## 目标

1. 在 `L0` 验证核（`crates/karsi-core`、`internal/verify`）修复 `Used <N> MTregisters` / `staticMaxWarps` 多行资源归并解析，并新增 MACA C++ `KP29–KP31` 静态预检规则。
2. 在 `L0` 知识与硬件层（`kb/`、`kb/curated/`、`hardware/profiles/`）沉淀 Soft-FP8 MoE 结构招式卡、`mxcc` 双缓冲溢出/重排负向卡及 `-resource-usage` 驻留台阶说明。
3. 在 `L1/L3` 简报与战役引导层（`internal/brief`、`internal/search`）输出 MACA C++ 首屏 `KP29–KP31` 红线、推荐 MoE/MACA 卡片及“诊断指标非优化目标”反空转护栏。
4. 在配套套件（`examples/maca_adapter`、`examples/aka_share_kit`）提供 C600 `prefill_moe` 分层早停适配器（含本地分派合法性预检、`SOURCES.json` 按角色最小重编、Poisoned Graph 逐位校验）并同步 `aka_t0_lint.py`。

## 非目标

- 不修改 `internal/store` 的 SQLite schema。
- 不在公开仓库硬编码未脱敏芯片峰值算力、内网路径或凭据。
- 不把算子评测绑定到单一 `.cu` 文件（保留多角色 `.so` 与 Python 分派协同演进）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：网关归属 `internal/gateway`，工具面归属 `internal/tools`，探针归属 `internal/probe`，调度归属 `internal/scheduler`，SQLite 存储归属 `internal/store`，子进程隔离归属 `internal/proc`。
- 保持 `CGO_ENABLED=0`（允许纯 Go `modernc.org/sqlite`）、`C9` 零孤儿导出与现有仓库示例自过 `karsi-verify lint`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `KP29` 仅拦截运行期位与/取模双缓冲下标及由其赋值的变量 | 精准捕获 `ks & 1` 触发的 `mxcc` local-memory spill 且零误报 | 拦截全部变量下标：会误杀 `#pragma unroll` 编译期展开循环 |
| `KP30` 仅检查异步 `LDG_B*` 管线内的部分排空 `arrive_gvmcnt(N>0)` | 避免误伤全量排空 `arrive_gvmcnt(0)` 与现有 `probe_1d_phase_cycles.cu` | 拦截全部 `arrive_gvmcnt`：对同步全排空探针产生误报 |
| `SOURCES.json` 按 `common/` vs 单角色目录分流重编 | 仅改动公共头文件时才全量重编，缩短单轮构建耗时 | 每次全量重编 8 个扩展库：单轮编译耗时放大数倍 |
| `prefill_moe` 采用 `4 smoke -> 10 full` 分层早停 | 先覆盖 `small-auto`、交叉点、`generic/range`、`packed` 四条路线筛查 | 每轮直跑全量 10 档：非法或慢候选浪费卡时 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 验证核与KP规则 | P2 `L0` MoE知识卡与硬件档 | P3 `L1/L3` 首屏红线与简报护栏 | P4 MoE分层适配器与共享Lint |
|---|---|---|---|---|
| 1 L0 验证核与 KP29–KP31 | X | | | |
| 2 L0 MoE 知识卡与硬件档 | X | X | | |
| 3 L1/L3 首屏红线与简报护栏 | X | X | X | |
| 4 MoE 分层适配器与共享 Lint | X | X | X | X |

## 验收标准

1. 当输入包含 `Function properties for ...`、`stack frame`/`spill` 与 `maca info : Used 252 MTregisters, 28 STregisters, 66560 bytes shared mem, staticMaxWarps: 2` 时，`karsi-verify` 与 `internal/verify` 归并输出精确寄存器/SMEM/spill/staticMaxWarps 且不误入 `ptxas` 分支；`KP29–KP31` 命中非法样例且对 `#pragma unroll`、`arrive_gvmcnt(0)`、`__launch_bounds__(512)` 零误报。验证：`cargo test --workspace && go test ./internal/verify/...`。
2. 当检索 MACA Soft-FP8 MoE 或 `mxcc` 双缓冲溢出关键词时，`kb.Store` 命中两张新 curated 卡片与 `TRAP_10–12`，且硬件档说明 `-resource-usage` 与 `staticMaxWarps` 驻留台阶。验证：`go test ./internal/kb/...`。
3. 当 MACA C++ 战役调用 `buildT0Redlines` / `firstScreenKBIndex` 与 `brief.Build` 时，首屏输出 `KP29–KP31` 红线、置顶新 MACA/MoE 卡片（不泄漏至 CUDA/ROCm）并在 `MaxBytes` 内包含 `diagnostic_guardrail` 行。验证：`go test ./internal/brief/... ./internal/search/...`。
4. 当运行 `test_c600_prefill_moe_adapter.py`、`test_aka_share_kit.py` 及全量门禁时，覆盖分派合法性、角色重编、`SOURCES.json` manifest 暂存、Poisoned Graph QA、资源解析与 C++ `KP29–KP31` 共享 lint，且全部检查通过。验证：`make test && make test-race && make check && ./bin/kernel-agent-rsi leak-check .`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 `crates/karsi-core` 与 `internal/verify` | 1 |
| M2 | P2 `kb/`、`kb/curated/`、`hardware/profiles/` | 2 |
| M3 | P3 `internal/brief` 与 `internal/search` | 3 |
| M4 | P4 `examples/maca_adapter`、`examples/aka_share_kit`、审查与归档推送 | 1–4 |

## 待决定

- 无（按默认值执行）。
