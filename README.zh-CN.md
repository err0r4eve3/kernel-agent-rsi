# kernel-agent-rsi

[English](README.md) | **简体中文**

面向 Agent 驱动 GPU 算子优化的 **Go + Rust（零 CGO、零 Python）评测底座**，内置**三层可溯源记忆**与 **RSI-Lint 机械闭环**——重点解决弱/快模型（如 Flash 级）容易绕过纯文字规则、反复重测基线和污染记忆的问题。

**本项目不是编码代理。** 内核由 Codex、Claude Code、Antigravity 或其他代理编写；本项目选方向、在后台评测每个内核、复测冠军并记账：

```bash
kernel-agent-rsi campaign start --baseline kernel.cu --adapter-spec adapter-spec.json --cases 1,2,3 --max-submissions 40
kernel-agent-rsi campaign run --agent codex --workspace ./work   # 也可以用 --agent claude 或 --agent custom -- <命令>
```

`start`、`next`、`submit`、`result`、`finish` 这 5 个操作同时是 MCP 工具和命令行命令，说明见 [Agent Protocol](docs/agent-protocol.md)。

## 核心架构（单真值，零 Python / 零 CGO）

- **Rust 确定性核心（`crates/karsi-core` → `karsi-verify`）**：通过 `karsi-ipc/v1` JSON-lines IPC 提供 7 态判决引擎（含可选 Bonferroni FWER 多重检验缩放）与 `regrade_diff`、双向 Variant Zoo 数值核验（分位数误差、cosine+范数比、KL、字节下限与 Roofline）、纯 Rust UQ 原语（CRC、Betting E-Process、`ShapeEarlyStopper`、`ShapeRouter`）、原生仓库泄漏扫描（`leak-check`）以及词法级统一机械 Linter（内核预检 `KP01–KP08`、记忆写入门 `ML01–ML10`、台账校验 `LL01–LL05`、确定性密钥脱敏 `redact_secrets`）。
- **Go 控制面（`cmd/kernel-agent-rsi`，`CGO_ENABLED=0`）**：
  - `internal/verify`：带 `CallTimeout`、`Setpgid` 独立进程组超时强杀（`-pgid SIGKILL`）与崩溃自动重启的 IPC 客户端，配套故障注入测试与共享黄金向量测试（`testdata/golden_vectors.json`）。
  - `internal/adapter`：纯 Go 进程隔离适配器（`adapter-synthetic` 与 `adapter-cmd`）、可选宿主内存/可运行进程守卫（防编译期 GPU=0% 但宿主 OOM）与原生 GPU 利用率监控（`nvidia-smi`/`rocm-smi`/`mx-smi`/`noop`/`mock`）。冷态协议禁止无证据伪造 `pre_call_flushes`，缺编译产物禁止退化伪签名。
  - `internal/profiler`：公开官方 profiler 集成（`ncu` / `nsys` / `mcprofiler` / `rocprofv3` / `custom`），支持进程组隔离采集与 `--parse-file` 离线解析，输出 `karsi-profile/v1` 并自动归档 L2；Rust `profiler.rs` 提供三限驻留线程数、单波判据、缺维上界自报、`mcprofiler` 固定采样窗口 `Total Cycles` 失真警示与瓶颈→杠杆路由。
  - `internal/memory`：文件为唯一真相源的三层记忆——L2 `episodes/`（只追加 JSONL + 快照 + SHA-256 + 规则脱敏，支持 `profile.raw` blob）、L1 `notes/`（`notes.lock` + 强制过 Rust `memlint` 写入门）、L0 `index.md`（预算与死链检查），配套 `closed-index`、`mixed-effects`、`recall` 与非破坏性 `regrade`。
  - `internal/funnel`：`T0 词法预检 → [compile-only 影响半径 diff] → T1 基线缓存 + UQ 早停筛查 → T2 新鲜隔离 ABBA/BAAB 终审` 分级漏斗，自动输出 `VERDICT.md` 并支持 `--allow-identical-cases`。
  - `internal/queue` / `internal/runner`：基于 POSIX `flock` 的单卡 FIFO 队列与支持进程组回收（`Kill`）的本地/SSH 执行器。
  - `internal/rsi`：`guard > lint > gate > prose` 规则执行者表（禁止静默降级）、`dream` 离线暂存、`rsi gate`（严格在 `$HOME` 外沙箱运行 + 强制 `no_memory` 对照臂）及 `apply`/`rollback` 备份。
  - `internal/mcp`：低熵 stdio MCP JSON-RPC 2.0 服务（`recall`、`note_write`、`lint`、`screen`、`profile_analyze`、`closed_index`、`mixed_effects`、`kb_search`、`diag_ptxas`、`diag_sanitizer`、`amdahl_rank`、`export_rlvr`、`queue_status`、`archive_diff`）。
  - `internal/search`：自主搜索与进化编排引擎（`hillclimb` / `beam` / `mcts` / `map-elites` + 多岛迁移）、模板化参数 `autotune`、Bounded Reflector（默认 3 次修复重试）、可插拔 `Proposer`（`cmd` / `openai` / `mock`）与 Speedup–Cost Pareto Lift 计算。
  - `internal/kb` + `kb/`：纯 Go 只读硬件约束与 Kernel Zoo 知识库检索（7 张脱敏通用参考卡）。
  - `internal/bench`：FlashInfer-Bench trace 导入、Amdahl 端到端瓶颈排序与等预算工具消融报告。
  - `internal/queue/pool.go`：多卡 GPU Pool（每槽位独立 `flock` 单写者锁，支持并行 T1 筛查）。
  - **v0.6 慢模型自主引擎 & FlashMLA/MACA 增强**：
    - `internal/patch` & `internal/brief`：极简 `SEARCH/REPLACE` / `param_overrides` 手术刀补丁引擎（注释/字符串感知括号平衡校验、原子写）与字节上限单轮压缩简报（`<= 3600 B`，优先保留 `CLOSED_REFUTED` / 混合效应 / 瓶颈与 Bandit 指令）。
    - `internal/search` 升级：SSE 流式滑窗超时（`--stream --chunk-timeout`）、`reasoning_content` + `<think>` 剥离、本地免密自部署端点、批量提案 + 零 LLM 回合硬件静态剪枝多保真 `autotune`、`PrefetchDepth` 异步流水线（重叠加速慢模型生成与单卡评测）、`PerCaseBest` 专家组合 + UCB1 Bandit 调度、C/C++ `dispatch_router.h` 代码生成与断点续跑。
    - Rust 核心：`oracle::attention_roofline`（FlashMLA 共享潜在 KV / FlashAttention / DSA 稀疏注意力 Roofline）、`diag::parse_compiler_diag`（`ptxas`/LLVM/HIP/MACA ≤15 行去重错误摘要）、`route_fit` 组合收益增强与 `route_select`。
  - **v0.7–v0.9 自主进化（慢模型 GLM-5.3 + C600/MACA + FlashMLA/DSA 实战版）**：
    - **C/CUDA 预处理修复 + warp64/注意力规则（`KP11–KP14`）**：修复 `#include <fstream>` / `#pragma` 被误当注释剥离的问题；在 `target_warp_size=64` 下拦截 32 通道掩码、缺 `offset=32` 的 shuffle 与发散 `__syncthreads()`。
    - **Profiler 阻塞归因与诊断升级**：解析 `ncu`/`mcprofiler` stall 指标并路由到具体杠杆（`long_scoreboard`/`barrier`/`bank_conflict`/低 L2 命中率）；新增 `diag resource-diff`（跨编译器 VGPR/SGPR/AGPR/LDS/spill/占用率变化）与 `diag numerical`（自动分类 `CONSTANT_SCALE_ERROR`、`BOUNDARY_TAIL_ERROR`、`WARP_OR_SPLIT_REDUCTION_ERROR` 等）。
    - **高保真 FlashMLA/DSA Roofline**：支持 FP8 NoPE + BF16 RoPE + scale 开销、Split-KV 部分和/LSE 字节开销、`gather_amplification`、`wave_efficiency` 与 `suggested_num_splits`。
    - **慢模型加速与零 LLM 进化**：APC 前缀缓存友好排布 + `prefix_cache_hit_pct` 遥测、`--disable-thinking-on-repair` 自适应思考预算、非盲修复 `ErrorWindow`、修复 Bandit 混合效应死循环、IDW 代理模型 `surrogate` 自动调参（消除重复 T2）、正交补丁交叉（`A ⊕ B`）与多卡 `--devices` 并行 T1 筛查。
    - **真编译级校验**：60+ 点 C11/C++17 `dispatch_router.h` 与 Rust `route_select` 100% 对拍，以及真实 `cc` 编译的 C FlashMLA 微核端到端 4 阶段闭环测试。

## 快速开始

```bash
# 构建 Rust 确定性核与零 CGO Go 控制面
make build

# 运行全量 Rust + Go 单测、黄金向量、IPC 故障注入与进程组回收测试
make test

# 运行 Go 竞态检测
make test-race

# 运行自检、原生 leak-check 与端到端 demo（含分级漏斗）
make check
```

### 离线安装包与编码代理接入

GitHub Release 压缩包（`linux-amd64` / `linux-arm64` musl 静态链接、`darwin-arm64`）已打包全部 5 个二进制、`kb/` 知识库、`docs/` 经验文档、`templates/` 模板、`skills/kernel-agent-rsi/`、`examples/` 适配器示例、`install.sh` 与 `CODEX-START.md`。解压后直接运行：

```bash
tar -xzf kernel-agent-rsi-<version>-linux-amd64.tar.gz
cd kernel-agent-rsi-<version>-linux-amd64
./install.sh --adapter-spec /path/to/adapter-spec.json
```

客户端、安装参数、首条指令和慢模型设置见 [docs/codex-bundle.md](docs/codex-bundle.md)。

## 真实 GPU 与官方 Profiler 接入（零 Python）

- [examples/cuda_adapter/README.md](examples/cuda_adapter/README.md)：通过 `--adapter-spec` 接入 `nvcc`/CUDA 或 ROCm/HIP 二进制评测流程。
- [examples/maca_adapter/README.md](examples/maca_adapter/README.md)：`mxcc` / `mx-smi` / `mcprofiler` 公开 CLI 接入模板与占位 `arch-spec.template.json`。
- [examples/flash_mla_playbook/README.md](examples/flash_mla_playbook/README.md)：面向极慢自部署 OpenAI 兼容模型的 DeepSeek FlashMLA / DSA 算子优化实战配置。
- [examples/profilers/README.md](examples/profilers/README.md)：通过 `profile --backend ncu|nsys|mcprofiler|rocprofv3|custom --arch-spec <spec.json>` 接入公开官方 profiler。

## 脱敏实战基线

源自一次 14 形状稀疏注意力算子优化战役（纯 DSL 约束、独立线上评测）：

| 指标 | 数值 |
|---|---|
| 记录的机制实验总数 | 2,314 |
| 有实测收益的实验数 | 295（12.7%） |
| 评测脚本加固提交（7 个脚本） | 23 |
| 工作流规则修订次数 | 42 |
| 单个候选完整资格检查项 | 342 |
| 14 形状总耗时（基线 → 冻结） | 643 us → 231 us（2.8x） |
| 变异体误差（`scale=0.125` vs `scale=1.0`） | ~0.0027（绕过 `atol=1e-2`） vs ~2.39（被拦截） |

详见 [docs/architecture.md](docs/architecture.md)、[docs/evaluator-hardening.md](docs/evaluator-hardening.md) 与 [docs/decisions.md](docs/decisions.md)。

## 开源协议

[MIT](LICENSE)
