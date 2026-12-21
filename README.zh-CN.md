# kernel-agent-rsi

[English](README.md) | **简体中文**

这是一套面向 AI Agent GPU 算子优化的“评测器先行（Evaluator-First）”工程框架。很多算子优化流程只依赖默认容差测试和单进程测速，因此容易放过漏算、缓存复用或外部负载干扰；不过，如果先把评测器和护栏做硬，再让 Agent 在受约束的漏斗里搜索，就能稳定沉淀真实收益。具体来说，框架分为内外两环：内环运行独立进程成对冷态基准并给出 7 态判决，外环则依据真实事故和变异测试单调收紧评测器本身。

核心包仅依赖 **Python 3.10+ 标准库**，所以无需 GPU 也能在本地和 CI 跑通完整演示与测试。

```mermaid
flowchart TB
  subgraph INNER["内环：单变量算子优化漏斗"]
    S1["1. 选题与查重<br/>closed-index + 物理字节下限 + 消融上界"]
    S2["2. 单变量候选与静态预检<br/>显式 --control + AST 合规检查 + native 身份绑定"]
    S2B["2b. 可选 UQ 预算门<br/>精英池隔离 + CRC 校准 + 多形状早停 + 形状路由"]
    S3["3. 隔离成对微基准<br/>1进程×1源码×1形状 · ABBA/BAAB · 逐次 L2 冲刷 · 外部 GPU 占用守卫"]
    S4["4. 变异加固正确性门<br/>多尺度探针 · NaN 毒化输出 · 同址数据改写 · 代数线性检验"]
    S5["5. 组合、台账与冻结<br/>单 GPU 单写者 · EXPERIMENTS.tsv + NOTES(<=40行) + SHA256SUMS"]
    S1 --> S2 --> S2B --> S3 --> S4 --> S5
  end

  subgraph OUTER["外环：评测器单调加固"]
    INC["真实事故 / 假阳性 / 噪声误判"]
    MUT["变异检验检查器本身"]
    UP["升级到最高可执行层：<br/>守卫 -> 脚本/Lint -> 回归测试 -> 文字规则"]
    INC --> MUT --> UP
  end

  S3 -.->|"7 态判决"| OUTER
  S4 -.->|"检出漏算或快过物理下限"| OUTER
  OUTER -.->|"只允许收紧"| INNER
```

## 快速开始

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi
pip install -e .

# 零 GPU 演示：scale=0.125 陷阱、变异测试、隔离成对评测、台账校验
python3 examples/sparse_attention_demo/run_demo.py

# 内置检查器自测与全量单元测试
kernel-agent-rsi oracle-selftest
python3 -m unittest discover -s tests -v
```

## 实战脱敏数据

本框架抽象自一次 14 形状因果稀疏注意力算子的连续优化过程，全程受纯 DSL 合规约束并由独立线上评测打分；下表列出了对应的脱敏统计指标。在排查过程中，只要留有评测漏洞（比如未命中目标分支、外部 GPU 活动或低方差输入），搜索就会迅速退化为追逐假收益，因此评测器加固与算子改写同样关键。

| 指标 | 数值 |
|---|---|
| 机制实验记录总数 | 2,314 |
| 有实测收益的实验 | 295（12.7%） |
| 评测脚本加固提交（7 个脚本去重） | 23 次 |
| 协作规则修订 | 42 次 |
| 单个候选的完整资格检查 | 342 项 |
| 14 形状合计耗时（基线 -> 冻结版） | 643 µs -> 231 µs（2.8×） |
| 变异体误差：`scale=0.125` 与 `scale=1.0` 对比 | 约 0.0027（绕过 `atol=1e-2`） vs 约 2.39（被拦截） |

关于 7 起真实加固事故以及 15 项工作流写回经验，可以参考 [docs/evaluator-hardening.md](docs/evaluator-hardening.md)。

## 核心模块

| 模块 | 职责 |
|---|---|
| `kernel_agent_rsi/gpu_monitor.py` | 可插拔外部 GPU 占用监控（`nvidia-smi`、`rocm-smi`、`mx-smi`、`noop`、`mock`）及严格 `kernel-agent-rsi-env/v1` 校验 |
| `kernel_agent_rsi/verdict.py` | 7 态成对差值判决引擎与精简 `VERDICT.md` 渲染器 |
| `kernel_agent_rsi/paired.py` | 独立进程 ABBA/BAAB 成对微基准运行器（每进程只加载一份源码、一个形状） |
| `kernel_agent_rsi/oracle.py` | 源码绑定的留出集预留、`NaN` 毒化同址检查器、变异审计与物理字节下限告警 |
| `kernel_agent_rsi/preflight.py` | 纯 AST 静态合规与沙箱预检（绝不 import 候选代码） |
| `kernel_agent_rsi/pruning.py` | 可选标准库 UQ 原语：反馈隔离精英池、CRC 校准器、Betting E-Process 监控器与多形状早停 |
| `kernel_agent_rsi/routing.py` | 可选标准库预算约束形状分派路由器（`ShapeRouter` 与 `fit_router`） |
| `kernel_agent_rsi/ledger.py` | 11 列 `EXPERIMENTS.tsv` 校验、`closed-index` 查重矩阵与 `FREEZE.json` / `SHA256SUMS` 生成 |
| `kernel_agent_rsi/runner.py` | 可恢复的本地 / SSH 任务控制器（`prepare` / `start` / `status` / `follow` / `collect`），超时返回 75 |
| `kernel_agent_rsi/cli.py` | 统一命令行入口 `kernel-agent-rsi` |

## 7 态判决语义

在评估时，单对降时定义为 `100 * (1 - candidate / control)`，而经验噪声余量取 `max(floor_pct, 3 * stdev / sqrt(n_pairs))`。若冷冲刷、GPU 占用或 native 签名任一项异常，引擎会直接返回 `CHECK_MEASUREMENT` 并保留原始样本，避免把无效数据误读成收益或退化。

| 判决 | 含义 | 退出码 |
|---|---|---:|
| `GAIN` | 成对平均降时超过余量，且身份、冲刷、占用、正确性均通过 | 0 |
| `REGRESSION` | 成对平均退化超过余量 | 0 |
| `INCONCLUSIVE` | 进程对数不足（`< min_pairs`）或均值落在噪声余量内 | 0 |
| `NOISY` | 平衡调度前后半段或重复有效运行出现显著反向 | 0 |
| `CONTROL_ONLY` | 同源 A/A 在余量内，或显式声明未改动对照路径 | 0 |
| `INCORRECT` | 正确性检查失败或缺失 | 2 |
| `CHECK_MEASUREMENT` | 冷冲刷缺失/不符、外部 GPU 占用非零、缓存碰撞、native 签名漂移或 A/A 显著漂移 | 2 |

## Agent 技能与模板

为了方便直接接入现有工具链，仓库把即插即用技能放在 [skills/kernel-agent-rsi/SKILL.md](skills/kernel-agent-rsi/SKILL.md)（可复制到 `~/.claude/skills/` 或 `~/.agents/skills/`），同时在 [templates/](templates/) 里提供了 `AGENTS.md` 和 `NOTES.md` 等起步模板，涵盖 `CANDIDATES.md`、`EXPERIMENTS.tsv` 与 `policy.json`。

## 文档

- [架构与判决数学](docs/architecture.md)
- [预算剪枝、早停与路由](docs/uq-pruning.md)
- [评测器加固与事故表](docs/evaluator-hardening.md)
- [Agent 协作协议](docs/agent-protocol.md)
- [关键设计决策](docs/decisions.md)

## 许可

[MIT](LICENSE)
