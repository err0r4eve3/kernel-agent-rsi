# kernel-agent-rsi

[English](README.md) | **简体中文**

面向 Agent 驱动 GPU 算子优化的 **Go + Rust（零 CGO）评测底座**，内置**三层可溯源记忆**与 **RSI-Lint 机械闭环**——重点解决弱/快模型（如 Flash 级）容易绕过纯文字规则、反复重测基线和污染记忆的问题。

## 核心架构（零 CGO 进程边界）

- **Rust 确定性核心（`crates/karsi-core` → `karsi-verify`）**：通过 `karsi-ipc/v1` JSON-lines IPC 提供 7 态判决引擎与 `regrade_diff`、双向 Variant Zoo 数值核验（分位数误差、cosine+范数比、KL、字节下限与 Roofline）、纯 Rust UQ 原语（CRC、Betting E-Process、`ShapeEarlyStopper`、`ShapeRouter`），以及统一机械 Linter（内核预检 `KP01–KP07`、记忆写入门 `ML01–ML10`、台账校验 `LL01–LL05`、确定性密钥脱敏 `redact_secrets`）。
- **Go 控制面（`cmd/kernel-agent-rsi`，`CGO_ENABLED=0`）**：
  - `internal/memory`：文件为唯一真相源的三层记忆——L2 `episodes/`（只追加 JSONL + 快照 + SHA-256 + 规则脱敏）、L1 `notes/`（强制过 Rust `memlint` 写入门，验证 `sources` 出处）、L0 `index.md`（预算与死链检查），配套零 CGO 纯 Go BM25 可重建索引（`recall` 自动附带 L2 原文摘录）与非破坏性 `regrade`。
  - `internal/funnel`：`T0 静态预检 → T1 基线缓存 + UQ 早停筛查 → T2 新鲜隔离 ABBA/BAAB 终审` 分级漏斗，输出 `promotion_stats`。
  - `internal/queue` / `internal/runner`：基于 POSIX `flock` 文件锁的单卡 FIFO 队列（同一队列至多 1 个 `RUNNING` 作业）与可续传本地/SSH 执行器。
  - `internal/rsi`：`guard > lint > gate > prose` 规则执行者表（禁止静默降级）、`dream` 离线暂存、`rsi gate`（严格在 `$HOME` 外沙箱运行 + 强制 `no_memory` 对照臂）及 `apply`/`rollback` 备份。
  - `internal/mcp`：低熵 stdio MCP JSON-RPC 2.0 服务（`recall`、`note_write`、`lint`、`screen`、`queue_status`、`archive_diff`）。
- **薄适配器边界（`adapters/python/adapter_bridge.py`）**：通过 JSON 协议隔离调用现有 Triton / TileLang / PyTorch / CUDA / synthetic Python 适配器，核心层零 GPU 可完整测通。

## 快速开始

```bash
# 1. 构建并测试 Rust 确定性核
cargo build --bin karsi-verify
cargo test --workspace
cargo run --quiet --bin karsi-verify -- selftest

# 2. 构建并测试零 CGO Go 控制面
CGO_ENABLED=0 go build -o bin/kernel-agent-rsi ./cmd/kernel-agent-rsi
CGO_ENABLED=0 go test ./...
./bin/kernel-agent-rsi demo

# 3. 兼容过渡期 Python 演示与单测
pip install -e .
python3 examples/sparse_attention_demo/run_demo.py
python3 -m unittest discover -s tests -v
```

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
