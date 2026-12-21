# kernel-agent-rsi

[English](README.md) | **简体中文**

面向 Agent 驱动 GPU 算子优化的 **Go + Rust（零 CGO、零 Python）评测底座**，内置**三层可溯源记忆**与 **RSI-Lint 机械闭环**——重点解决弱/快模型（如 Flash 级）容易绕过纯文字规则、反复重测基线和污染记忆的问题。

## 核心架构（单真值，零 Python / 零 CGO）

- **Rust 确定性核心（`crates/karsi-core` → `karsi-verify`）**：通过 `karsi-ipc/v1` JSON-lines IPC 提供 7 态判决引擎（含可选 Bonferroni FWER 多重检验缩放）与 `regrade_diff`、双向 Variant Zoo 数值核验（分位数误差、cosine+范数比、KL、字节下限与 Roofline）、纯 Rust UQ 原语（CRC、Betting E-Process、`ShapeEarlyStopper`、`ShapeRouter`）、原生仓库泄漏扫描（`leak-check`）以及词法级统一机械 Linter（内核预检 `KP01–KP08`、记忆写入门 `ML01–ML10`、台账校验 `LL01–LL05`、确定性密钥脱敏 `redact_secrets`）。
- **Go 控制面（`cmd/kernel-agent-rsi`，`CGO_ENABLED=0`）**：
  - `internal/verify`：带 `CallTimeout`、`Setpgid` 独立进程组超时强杀（`-pgid SIGKILL`）与崩溃自动重启的 IPC 客户端，配套故障注入测试与共享黄金向量测试（`testdata/golden_vectors.json`）。
  - `internal/adapter`：纯 Go 进程隔离适配器（`adapter-synthetic` 与 `adapter-cmd`）与原生 GPU 利用率监控（`nvidia-smi`/`rocm-smi`/`mx-smi`/`noop`/`mock`），每次编译、参考解、校验、测速分属独立进程组。
  - `internal/memory`：文件为唯一真相源的三层记忆——L2 `episodes/`（只追加 JSONL + 快照 + SHA-256 + 规则脱敏）、L1 `notes/`（`notes.lock` + 强制过 Rust `memlint` 写入门）、L0 `index.md`（预算与死链检查），配套跨进程 `flock` 保护的纯 Go BM25 索引（`recall` 自动附带 L2 原文摘录）与非破坏性 `regrade`。
  - `internal/funnel`：`T0 词法预检 → T1 基线缓存 + UQ 早停筛查 → T2 新鲜隔离 ABBA/BAAB 终审` 分级漏斗，接入可选 `MonitorLoss` 漂移报警并输出 `promotion_stats`。
  - `internal/queue` / `internal/runner`：基于 POSIX `flock` 的单卡 FIFO 队列与支持进程组回收（`Kill`）的本地/SSH 执行器。
  - `internal/rsi`：`guard > lint > gate > prose` 规则执行者表（禁止静默降级）、`dream` 离线暂存、`rsi gate`（严格在 `$HOME` 外沙箱运行 + 强制 `no_memory` 对照臂）及 `apply`/`rollback` 备份。
  - `internal/mcp`：低熵 stdio MCP JSON-RPC 2.0 服务（`recall`、`note_write`、`lint`、`screen`、`queue_status`、`archive_diff`）。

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

## 真实 GPU 接入（零 Python）

详见 [examples/cuda_adapter/README.md](examples/cuda_adapter/README.md)，通过 `--adapter-spec` 接入 `nvcc`/CUDA 或 ROCm/HIP 二进制评测流程。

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
