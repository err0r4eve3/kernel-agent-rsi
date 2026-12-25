# kernel-agent-rsi

[English](README.md) | **简体中文**

面向 Agent 驱动 GPU 算子优化的 **Go + Rust（`CGO_ENABLED=0`、零 Python 控制面）评测与战役框架**，内置**封存战役账本**、**三层可溯源记忆**与 **RSI-Lint 机械校验循环**。

内核由外部编码代理（Codex、Claude Code、Antigravity、Gemini CLI 等）编写；`kernel-agent-rsi` 选定父节点与优化方向，在独立后台进程组中评测候选，最后用全新随机种子复测冠军并写入账本：

```bash
kernel-agent-rsi campaign start --baseline kernel.cu --adapter-spec adapter-spec.json --cases 1,2,3 --max-submissions 40
kernel-agent-rsi campaign run --agent codex --workspace ./work   # 也可传 --agent claude 或 --agent custom -- <命令>
```

`start`、`next`、`submit`、`result`、`finish` 五个战役操作同时通过 stdio MCP 和 CLI 暴露，协议细节见 [Agent Protocol](docs/agent-protocol.md)。

```mermaid
flowchart TB
  A["外部编码代理: Codex, Claude Code, Antigravity, Gemini CLI, 自定义代理"]
  subgraph GO["Go 控制面 (CGO_ENABLED=0: kernel-agent-rsi, karsi-ctl, karsi-relay, karsi-rsi)"]
    MCP["stdio MCP 服务与 CLI (internal/mcp, internal/tools)"]
    C["战役与进化搜索引擎 (internal/search, internal/campaign, internal/evo)"]
    F["分级漏斗 (internal/funnel): T0 词法与 ISA 门禁 -> T1 缓存与早停 -> T2 隔离 ABBA/BAAB"]
    Q["GPU 队列, PGID 进程组隔离与统一探针 (internal/queue, internal/scheduler, internal/proc, internal/probe)"]
    AD["进程隔离适配器与 Profiler (internal/adapter, internal/profiler)"]
    M["三层可溯源记忆, 硬件指纹库与 SQLite (internal/memory, hardware/profiles, internal/store)"]
    GW["LLM 网关, 外网顾问中继与 RSI 双循环 (internal/gateway, internal/relay, internal/rsi, internal/datarsi)"]
  end

  subgraph RS["Rust 确定性核心 (karsi-verify, karsi-ipc/v1 JSON-lines)"]
    V["7 态判决引擎, Bonferroni FWER, regrade_diff"]
    O["双向 Variant Zoo, 有符号与径向 ULP 偏置, Attention Roofline"]
    U["UQ 原语: CRC, Betting E-Process, ShapeEarlyStopper, ShapeRouter"]
    L["词法 Linter (KP01-KP28, ML01-ML10, LL01-LL05), 编译与数值诊断, leak-check"]
  end

  A <-->|"start, next, submit, result, finish"| MCP
  MCP --> C --> F --> Q --> AD
  MCP --> M
  C --> GW --> M
  GO <-->|"karsi-ipc/v1 (JSON-lines, 零 CGO, -pgid 超时回收)"| RS
  M -->|"强制过 memlint 写入检查"| L
```

## 快速开始

### 从源码构建与安装

需要 Go（版本见 `go.mod`）与 Rust stable 工具链：

```bash
git clone https://github.com/err0r4eve3/kernel-agent-rsi
cd kernel-agent-rsi

# 构建 Rust 确定性核 (target/release/karsi-verify) 与 4 个零 CGO Go 二进制 (bin/*)
make build

# 运行全量 Rust + Go 单测、黄金向量、IPC 故障注入与 PGID 进程组回收测试
make test

# 运行 Go 竞态检测
make test-race

# 运行架构契约检查、真边界审计、自检、leak-check 与零 GPU 端到端 demo
make check

# 一键安装二进制、kb/、hardware/、skill 与 MCP 配置到 ~/.local（可选 ADAPTER_SPEC=...）
make install ADAPTER_SPEC=examples/c_cpu_adapter/adapter-spec.json
```

### 从离线安装包安装

GitHub Release 预编译包（`linux-amd64` 与 `linux-arm64` musl 静态链接、`darwin-arm64`）包含全部 5 个二进制，以及 `kb/`、`hardware/`、`docs/`、`templates/`、`skills/kernel-agent-rsi/`、`examples/`、`install.sh`、`CODEX-START.md`、`MANIFEST.json` 与 `SHA256SUMS`：

```bash
tar -xzf kernel-agent-rsi-<version>-linux-amd64.tar.gz
cd kernel-agent-rsi-<version>-linux-amd64
./install.sh --adapter-spec /path/to/adapter-spec.json
```

暂时未定适配器时可传 `--adapter-later`，后续在启动战役时通过 `--adapter-spec` 指定。安装后确认 `~/.local/bin` 已加入 `PATH`。

---

## 接入指南

按运行环境选择对应的接入路径：

| 场景 | 推荐路径 | 入口 |
|---|---|---|
| 用 Codex、Claude Code、Antigravity 或 Gemini CLI 交互或无人值守写内核 | 路径 1：外部编码代理（MCP + Skill） | `install.sh` / `make install`、`campaign start`、`campaign run` |
| 接入自有 CUDA、ROCm/HIP、沐曦 MACA、Triton 或 C 算子评测工程 | 路径 2：自定义评测适配器 | `--adapter-spec adapter-spec.json` |
| 内网自部署 OpenAI 兼容模型直跑，或经人工脱敏桥接外网强模型 | 路径 3：内置搜索与顾问中继 | `kernel-agent-rsi optimize`、`karsi-relay` |
| 实时监控战役进度、查看四维归因瀑布，或离线沉淀经验与规则 | 路径 4：运维看板与离线 RSI 演进 | `karsi-ctl`、`karsi-rsi` |

### 路径 1：接入外部编码代理（MCP + Skill / CLI）

#### 1. 注册 MCP 服务并安装 Skill

源码构建后的 `./scripts/install_codex_bundle.sh` 与离线包解压后的 `./install.sh` 参数完全一致。改写已有配置文件前会自动备份为 `*.bak.karsi`，并保留 dotfiles 软链接：

```bash
# 自动识别本机已装客户端（默认装 Codex，检测到 claude / Antigravity 时一并配置）
./scripts/install_codex_bundle.sh --adapter-spec examples/cuda_adapter/adapter-spec.json

# 指定多个客户端，并把 skill 同步装进目标算子仓库
./scripts/install_codex_bundle.sh \
  --client codex --client claude --client antigravity \
  --project-dir /path/to/kernel-repo \
  --adapter-spec /path/to/adapter-spec.json

# 不跑完整安装，直接把 kernel-agent-rsi 合并写入任意 mcpServers JSON 配置文件
./bin/kernel-agent-rsi mcp \
  --adapter-spec /path/to/adapter-spec.json \
  --write-config ~/.gemini/config/mcp_config.json
```

| 客户端参数 | 写入的 MCP 配置位置 | Skill 安装位置 |
|---|---|---|
| `--client codex` | `~/.codex/config.toml`（写入 `[mcp_servers.kernel-agent-rsi]` 并放行显卡与工具链 `env_vars`） | `~/.agents/skills/kernel-agent-rsi` |
| `--client claude` | `claude mcp add --scope user kernel-agent-rsi` | `~/.claude/skills/kernel-agent-rsi` |
| `--client antigravity` | `~/.gemini/config/mcp_config.json`（保留已有 `mcpServers`） | `~/.agents/skills/kernel-agent-rsi` |
| `--client gemini` | `~/.gemini/settings.json`（保留已有顶层配置与 `mcpServers`） | `~/.agents/skills/kernel-agent-rsi` |
| `--client other` / `--mcp-config <文件>` | `~/.local/share/kernel-agent-rsi/mcp.json`（传 `--mcp-config` 时同步合并写入目标文件） | `~/.agents/skills/kernel-agent-rsi` |

#### 2. 启动与运行战役（交互模式、无人值守、纯 CLI）

- **交互式会话**：先由人工锁定基线、适配器、case 和预算（启动后评测脚本与基线即封存），再在同一工作目录向编码代理发指令：
  ```bash
  kernel-agent-rsi campaign start \
    --baseline kernel.cu \
    --adapter-spec adapter-spec.json \
    --cases 1,2,3 \
    --max-submissions 40 \
    --max-wall-seconds 28800
  ```
  发给代理的首条指令：
  ```text
  用 kernel-agent-rsi skill 继续当前战役，直到预算用完，最后汇报 campaign_finish 给出的提速。
  ```

- **无人值守多会话启动器**：会话结束、上下文满或断流后自动拉起新会话续跑，为 Claude Code 自动注入 `Stop` hook，预算耗尽后自动用全新种子复测冠军并输出报告：
  ```bash
  kernel-agent-rsi campaign run --agent codex --workspace ./work
  kernel-agent-rsi campaign run --agent claude --model claude-sonnet-4-6 --workspace ./work
  kernel-agent-rsi campaign run --agent custom --workspace ./work -- my-agent --mcp {mcp_config} {prompt}
  ```
  每轮会话日志与 token 统计保存在 `.karsi-campaigns/<战役 ID>/sessions/`。

- **纯命令行模式（无 MCP 客户端时）**：
  ```bash
  kernel-agent-rsi campaign next
  kernel-agent-rsi campaign submit --path cand.cu --parent root --purpose quick --family vec-load --hypothesis "float4 向量化访存减少全局内存事务" --wait
  kernel-agent-rsi campaign submit --path cand.cu --parent root --purpose score --family vec-load --hypothesis "float4 向量化访存减少全局内存事务" --wait
  kernel-agent-rsi campaign finish
  ```
  `--purpose ablate` 用于裁掉某个阶段测耗时上限（不校对数值、不参与晋级），`quick` 用于快速正确性校验与短测时，`score` 跑完整分级漏斗并参与冠军评选。

- **MCP 工具集与目录边界**：`kernel-agent-rsi mcp` 默认使用 `--tools campaign`，只暴露不绕过账本的战役工具与只读查询（`kb_search`、`kb_get`、`hw_get`、`profile_analyze`）。需要在战役外直接调用 `screen`、`lint`、`recall` 等底层工具时传 `--tools all`；需要读写工作目录以外的路径时重复传 `--allow-root <目录>`。内网慢模型在 Codex 下的超时配置见 [docs/codex-bundle.md](docs/codex-bundle.md)。

### 路径 2：接入自有算子与硬件适配器（`--adapter-spec`）

`adapter-cmd` 为每个评测阶段分配独立的操作系统进程组（编译、参考真值、正确性校验、Sanitizer 与计时互不干扰），控制面无需依赖 Python。最小 `adapter-spec.json` 示例：

```json
{
  "compile_cmd": ["nvcc", "-O3", "--ptxas-options=-v", "-arch=sm_89", "{spec_dir}/harness.cu", "{source}", "-o", "{artifact}"],
  "reference_cmd": ["{spec_dir}/build/reference_runner", "--case", "{case}", "--mode", "{mode}", "--seed", "{seed}", "--out", "{ref_out}"],
  "check_cmd": ["{artifact}", "--mode", "check", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}", "--oracle-out", "{oracle_out}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--seed", "{seed}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"],
  "harness_files": ["harness.cu", "reference_runner.cu"],
  "structured_errors": true,
  "timeout_sec": 120,
  "isolate_env": ["CUDA_CACHE_DISABLE=1"]
}
```

适配器必须满足四项约束。
- **占位变量**：支持 `{source}`、`{artifact}`、`{case}`、`{mode}`、`{seed}`、`{ref_out}`、`{oracle_out}`、`{samples}`、`{flush_bytes}`、`{cache_dir}`、`{device_index}` 与 `{spec_dir}`（`adapter-spec.json` 所在目录）。
- **评测脚本封存**：`harness_files` 及命令引用的脚本文件均计入缓存签名并在战役期间封存；评测前后哈希变化会把当次提交标为 `void`，不扣预算。
- **冷态刷新证明与测后重放**：`cold` 模式下 `bench_cmd` 标准输出必须返回 `{"samples_us":[...],"pre_call_flushes":N}`（`N > 0`，或配置 `flush_cmd`），无证据伪造冷态标签会被直接判为 `CHECK_MEASUREMENT`。计时进程在最后一次采样后用 `seed + KARSI_REPLAY_SEED_OFFSET` 在同一进程内做一次不计时的正确性重放（`post_bench_replay`）。
- **单次冒烟验证**：正式开跑前先用 `screen` 验证适配器链路：
  ```bash
  kernel-agent-rsi screen --control baseline.cu --candidate candidate.cu --cases 1,2 --adapter-spec adapter-spec.json
  ```

随仓提供的适配器模板、Profiler 接入与硬件指纹库：

| 目录 / 文件 | 目标技术栈 | 说明 |
|---|---|---|
| [examples/c_cpu_adapter/](examples/c_cpu_adapter/README.md) | 宿主机 C (`cc`) | 零 GPU 原生编译完整漏斗样例（`control.c`、`fast.c`、`broken.c`） |
| [examples/cuda_adapter/](examples/cuda_adapter/README.md) | NVIDIA CUDA (`nvcc`) | `ptxas` 寄存器/溢出解析、`compute-sanitizer`、L2 冷态刷新、编译产物签名校验 |
| [examples/adapters/rocm-hip.json](examples/adapters/README.md) | AMD ROCm (`hipcc`) | 原生 HIP 编译评测，配套 [hardware/profiles/rx7900xtx-gfx1100.json](hardware/README.md) |
| [examples/maca_adapter/](examples/maca_adapter/README.md) | 沐曦 MACA (`mxcc`) | `mx-smi`、`mcprofiler`、`bwrap` 沙箱、`remote-ssh-worker.sh`、Day-0 微基准探针、Wave64 `KP11–KP14`/`KP22–KP25` |
| [examples/flashinfer_trace_adapter/](examples/flashinfer_trace_adapter/) | PyTorch / Triton / FlashInfer | `lint-policy.triton.json`（`KP18–KP21`、`KP27`），非连续 stride / 高 logit / 双跑确定性运行时检查 |
| [examples/adapters/](examples/adapters/README.md) | Triton、KernelBench、FlashInfer | 声明式外部评测桥接模板（`triton-bridge.json`、`kernelbench-bridge.json`、`flashinfer-bridge.json`） |
| [examples/flash_mla_playbook/](examples/flash_mla_playbook/README.md) | FlashMLA / DSA 稀疏注意力 | 自部署模型搜索配置、注意力 Roofline 负载、参数扫掠与 `dispatch_router.h` 生成 |
| [examples/profilers/](examples/profilers/README.md) | `ncu`、`nsys`、`mcprofiler`、`rocprofv3`、`custom` | 外部 `--arch-spec` 注入、三限占用率与单波诊断、stall 瓶颈到优化动作路由、`--parse-file` 离线解析 |
| [hardware/](hardware/README.md) | 双指纹硬件知识库 | `hw probe\|import\|record\|show\|export`，分离 `hardware` 拓扑事实与 `toolchain` 驱动/编译器时效 |

### 路径 3：内置自主搜索与内网脱敏顾问中继

环境内未部署外部编码代理时，可直接用 `optimize` 对接自部署 OpenAI 兼容端点（vLLM、SGLang、LiteLLM）或自定义命令提案器：

```bash
# 启用 GPU 工具微循环（quick_eval / profile_kernel / submit_candidate）运行自主搜索
./bin/kernel-agent-rsi optimize \
  --config examples/flash_mla_playbook/optimize-config.slow-llm.json \
  --proposer openai \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model glm-5.3 \
  --allow-no-api-key \
  --use-tool-loop \
  --stream --disable-thinking-on-repair --enable-crossover --devices 0

# 零 LLM 硬件静态剪枝多保真参数自动调优
./bin/kernel-agent-rsi autotune --template kernel.cu.tmpl --tune-space space.json --control parent.cu --cases 1,2 --adapter-spec adapter-spec.json
```

在**无外网隔离容器**中，若内网只有中小规模自部署模型，`karsi-relay` 可把战役状态压缩成 `<= 6 KB` 的脱敏咨询包（自动打码路径、IP、主机名与密钥），经人工粘贴给外网强模型后，把回复解析为带编辑护栏的假设卡队列驱动内网模型执行（详见 [docs/relay.md](docs/relay.md)）：

```bash
# 1. 启动本地中继网页控制台 (http://127.0.0.1:8765)，复制脱敏咨询包并粘贴外网回复入队
./bin/karsi-relay serve --queue relay/queue.json --config optimize-config.json --summary out/optimize-summary.json

# 2. 以 karsi-relay 作为带编辑护栏的 proposer 驱动内网模型逐卡实验
KARSI_PROPOSER_TIMEOUT=35m ./bin/kernel-agent-rsi optimize --config optimize-config.json \
  --proposer cmd --proposer-cmd '["./bin/karsi-relay","propose","--queue","relay/queue.json",
    "--inner","openai","--base-url","http://127.0.0.1:8000/v1","--model","glm-5.3","--allow-no-api-key",
    "--log","relay/guard.jsonl"]'
```

### 路径 4：实时监控看板、因果归因与离线 RSI 演进

```bash
# 终端实时监控面板（聚合 SQLite 战役库、运行摘要、评测队列与中继护栏日志）
./bin/karsi-ctl watch --summary out/optimize-summary.json --queue .karsi-queue --guard-log relay/guard.jsonl

# 渲染四维白盒归因瀑布（意图三元组、静态 ISA/资源差分、SOL 四分桶耗时与 hunk dropout 定价）
./bin/karsi-ctl explain --run-dir out/

# 启动本地凭据注入出站网关（沙箱进程只拿占位 token，网关在边界注入真实密钥）
./bin/karsi-ctl gateway serve --rules gateway-rules.json --default-upstream https://api.openai.com

# 导入战役结果至 SQLite Data RSI，审计战役轨迹框架瓶颈，提炼 ACE 经验条目并运行四阶段演进流水线
./bin/karsi-rsi audit-trajectory --db .karsi-campaigns --format md
./bin/karsi-rsi ingest --db karsi.db --campaign mla-r1 --arch sm_89 --memory-root .karsi-memory --summaries out/optimize-summary.json
./bin/karsi-rsi curate --db karsi.db --campaign mla-r1
./bin/karsi-rsi transfer --db karsi.db --from mla-r1 --to mla-r2 --arch sm_89 --bottleneck memory
./bin/karsi-rsi flywheel --db karsi.db --campaign mla-r1 --arch sm_89 --state-dir .karsi-rsi-state --out-dir out/rsi-flywheel
```

---

## 二进制、脚本与环境参考

### 5 个二进制职责

| 二进制 | 语言 | 职责 |
|---|---|---|
| `bin/kernel-agent-rsi` | Go (`CGO_ENABLED=0`) | 主控制面 CLI：`campaign`、`screen`、`replay`、`optimize`、`autotune`、`profile`、`diag`、`hw`、`kb`、`memory`、`brief`、`patch`、`probe`、`bench`、`queue`、`rsi`、`mcp` 及内置适配器 |
| `target/release/karsi-verify`（安装包内位于 `bin/karsi-verify`） | Rust | 单真值确定性核心（`karsi-ipc/v1`）：7 态判决、FWER、Variant Zoo、有符号与径向 ULP 偏置、Roofline、UQ 原语、词法 Linter（`KP01–KP28`、`ML01–ML10`、`LL01–LL05`）、密钥脱敏、`leak-check` |
| `bin/karsi-ctl` | Go (`CGO_ENABLED=0`) | SQLite 战役治理（`init`、`seal`、`verify`、`headroom`）、宣称/停机 `review`、`watch` 实时看板、`explain` 归因瀑布、`harness` 校验、`task` 生命周期与 `gateway serve` |
| `bin/karsi-relay` | Go (`CGO_ENABLED=0`) | 隔离网人工顾问中继（`serve`、`digest`、`ingest`、`queue`、`skip`、`sync`、`export --format aka`）与弱模型编辑护栏 `propose` |
| `bin/karsi-rsi` | Go (`CGO_ENABLED=0`) | SQLite 数据与 Harness 双循环 RSI（`ingest`、`curate`、`active-context`、`transfer`、`rubrics`、`audit-trajectory`、`distill`、`audit`、`export`、`regrade-rebuild`、`evolve-rules`、`evolve-harness`、`flywheel`、`rollback`） |

### 仓库脚本与 Makefile 目标

`scripts/` 下全部脚本均为纯 POSIX `sh`（零 Python），可直接在无外网隔离容器中运行：

| 脚本 / 目标 | 作用 |
|---|---|
| `scripts/install_codex_bundle.sh`（`make install`，离线包内为 `./install.sh`） | 安装 5 个二进制、`kb/`、`hardware/`、`docs/`、`templates/`、`examples/`、`skills/kernel-agent-rsi/` 并注册 MCP 服务（支持 `codex`、`claude`、`antigravity`、`gemini`、`other` 与 `--mcp-config`），安装后自动执行离线 `selftest` 与 `kb`/`hw` 发现校验 |
| `scripts/package_release.sh`（`make release-bundle`） | 生成 `dist/kernel-agent-rsi-<ver>-<target>.tar.gz`、`.sha256`、`MANIFEST.json` 与 `SHA256SUMS`；传 `--verify` 时在隔离临时目录跑完解压、dotfiles 软链接保护、源码目录直装、`selftest`、`kb`/`hw` 发现与 stdio MCP 冒烟测试 |
| `scripts/arch_lint.sh`（包含在 `make check`） | 读取 [docs/arch-contract.json](docs/arch-contract.json) 执行 `A1–A7` 架构边界检查：L0→L4 下三角依赖、`internal/gateway` 唯一出站 HTTP、`internal/probe` 唯一硬件探针边界、`internal/proc` 唯一 PGID/子进程边界、零孤儿包与 `Makefile` CLI 构建覆盖（支持 `--selftest`） |
| `scripts/real_boundary_audit.sh`（包含在 `make check`） | 执行 `C1–C6` 真边界接线审计：`examples/*/*.json` 相对路径存在性、示例 `.cu/.c/.py` 内核过 T0 `karsi-verify lint kernel`、核心验证与搜索 API 的非测试调用方、活跃 `specs/` 与 `go.mod` 一致性、`arch_lint.sh` 与 `OptimizeConfig` 字段消费检查（支持 `--selftest`） |

### 环境变量

| 变量名 | 默认值 / 自动发现 | 作用 |
|---|---|---|
| `KARSI_CAMPAIGN_ROOT` | `.karsi-campaigns` | 战役账本、源码快照与 `sessions/` 会话日志根目录 |
| `KARSI_VERIFY_BIN` | 自动发现（`target/release/`、`bin/`、`PATH`） | 显式指定 `karsi-verify` Rust 二进制路径 |
| `KARSI_KB_DIR` | 自动发现（`./kb`、`<安装目录>/kb`） | 只读硬件约束与 Kernel Zoo 参考卡目录 |
| `KARSI_HARDWARE_DIR` | 自动发现（`./hardware/profiles`、`<安装目录>/hardware/profiles`） | 公开双指纹硬件档案目录（`karsi-hardware-profile/v1`） |
| `KARSI_MEMORY_ROOT` | `.karsi-memory` | `optimize` 默认三层可溯源记忆根目录 |
| `KARSI_DB_PATH` | （可选） | `optimize` 长程经验库与调度记录 SQLite 路径 |
| `KARSI_RSI_STATE_DIR` | `.karsi-rsi-state` | 晋级 `verifier_rules.json` 与 Harness RSI 状态及回滚备份目录 |
| `KARSI_GPU_LOCK_DIR` | `/tmp/karsi-gpu-locks-<uid>` | 跨进程每卡 `flock` 互斥锁目录 |
| `KARSI_ADAPTER_TIMEOUT_SEC` | 适配器 `timeout_sec` | 覆盖适配器单步子进程超时秒数 |
| `KARSI_PROPOSER_TIMEOUT` | `30m` | `--proposer cmd` 外部提案进程超时时长（Go duration，如 `35m`） |
| `KARSI_ENV_PASSTHROUGH` | 自动放行非密钥变量 | 逗号分隔的额外环境变量名，允许透传进隔离子进程 |

### 常用 CLI 命令速查

```bash
# Rust 确定性核 (karsi-verify)
./target/release/karsi-verify selftest
./target/release/karsi-verify leak-check .
./target/release/karsi-verify lint kernel examples/sparse_attention_demo/bad_kernel.txt
./target/release/karsi-verify lint memory note.md
./target/release/karsi-verify roofline --measured-us 1200 --flops 1e9 --bytes 4e6 --peak-gflops 1000 --bandwidth-gbps 1000

# 分级漏斗评测、晋级策略离线重放与 Profiler 采集/解析 (kernel-agent-rsi)
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --record-file recording.jsonl
./bin/kernel-agent-rsi screen --control parent.cu --candidate cand.cu --cases 1,2,3 --adapter-spec examples/cuda_adapter/adapter-spec.json --promotion-rule guardrail --guardrail-pct 3
./bin/kernel-agent-rsi replay --recording recording.jsonl
./bin/kernel-agent-rsi profile --backend ncu --parse-file testdata/profilers/ncu_raw.csv --arch-spec examples/profilers/arch_generic_gpu.json --memory-root .karsi-memory
./bin/kernel-agent-rsi probe --host --env --gpu nvidia-smi --device 0

# 编译/资源/数值/IR 诊断、参数补丁与分派路由代码生成
./bin/kernel-agent-rsi diag compiler --file build.err
./bin/kernel-agent-rsi diag ptxas --file ptxas.log
./bin/kernel-agent-rsi diag resource-diff --control-log ctrl.log --candidate-log cand.log --arch-spec my-arch.json --threads 256
./bin/kernel-agent-rsi diag numerical --file check.err --warp-size 64
./bin/kernel-agent-rsi diag ir --file kernel.ptx --arch-spec my-arch.json
./bin/kernel-agent-rsi patch --control parent.cu --out cand.cu --param BLOCK_M=128 --param NUM_WARPS=8
./bin/kernel-agent-rsi bench attention-roofline --file examples/flash_mla_playbook/workloads_public.json --arch-spec my-arch.json
./bin/kernel-agent-rsi bench router-fit --file matrix.json --emit-header dispatch_router.h

# 硬件指纹库、三层可溯源记忆与 $HOME 外沙箱 RSI 门禁
./bin/kernel-agent-rsi hw probe --gpu auto --memory-root .karsi-memory
./bin/kernel-agent-rsi hw show --format summary
./bin/kernel-agent-rsi kb search --query "register spill occupancy"
./bin/kernel-agent-rsi memory closed-index --root .karsi-memory --closed-only
./bin/kernel-agent-rsi memory recall --root .karsi-memory --query "vec4"
./bin/kernel-agent-rsi memory regrade --root .karsi-memory --oracle-version oracle-v2 --floor-pct 1.0
./bin/kernel-agent-rsi memory export-rlvr --root .karsi-memory --file rlvr.jsonl --closed-only
./bin/kernel-agent-rsi rsi enforcers --root .karsi-memory
```

---

## 核心设计：Go + Rust 单真值、封存账本与三层记忆

在长周期算子搜索中，纯文字提示词容易被弱模型或快模型跳过，Python 与 Rust 双套判分实现也容易漂移：

- **单真值确定性核（`karsi-verify`）**：7 态判决、Bonferroni FWER 多重检验缩放、双向 Variant Zoo 与有符号/径向 ULP 偏置核验、UQ 原语、密钥脱敏、`leak-check` 及词法级机械 Linter（`KP01–KP28`、`ML01–ML10`、`LL01–LL05`）统一由 Rust 实现，Rust 与 Go 共用 `testdata/golden_vectors.json` 对拍。
- **进程组与 GPU 互斥边界（`internal/proc`、`internal/verify`、`internal/adapter`、`internal/queue`）**：每个子进程运行在独立 POSIX 进程组（`Setpgid`），超时发送 `-pgid SIGKILL` 清理整棵进程树并自动剥离敏感环境变量；跨进程 `flock` 保护每张 GPU、L2 追加写、L1 笔记锁与队列状态。
- **封存战役账本（`internal/search`、`internal/campaign`）**：战役启动即锁定基线、适配器、评测脚本、case 与预算。评测脱离代理会话在后台执行；任何封存文件在评测前后哈希不一致都会将结果置为 `void`（不扣预算），最终提速只采信全新随机种子下的冠军复测成绩。
- **分级反馈漏斗（`internal/funnel`）**：`T0` 词法预检（`KP01–KP28`）与静态 ISA/资源检查在碰 GPU 前拦截作弊与常见隐患（字符串内注释截断、反射、高层库转发 `KP21`、Wave64 32 位掩码隐患 `KP11–KP14`、Triton 32 位 `pid * stride` 溢出 `KP27`、未配对异步块屏障 `KP28`）；`T1` 复用基线缓存并用 `ShapeEarlyStopper` 快速淘汰慢候选；`T2` 执行全新进程隔离的 ABBA/BAAB 配对测时与同进程不计时 `post_bench_replay`。
- **三层可溯源记忆与双指纹硬件库（`internal/memory`、`hardware/profiles/`）**：只追加的 L2 `episodes/`（JSONL + 快照 + SHA-256 + 复测翻盘 `supersedes` 修正记录）支撑经 `memlint` 校验的 L1 `notes/` 与受字节预算约束的 L0 `index.md`。硬件档案将 `hardware` 拓扑属性与 `toolchain` 驱动/编译器属性分开指纹化，升级编译器只把 `toolchain` 条目标为 `stale`。
- **RSI 执行阶梯与 `$HOME` 外沙箱验证（`internal/rsi`、`internal/harness`）**：规则优先落在最强执行层（`guard > lint > gate > prose`）。离线 `dream` 与 `karsi-rsi` 先写入暂存区，在 **`$HOME` 之外的隔离沙箱**内跑完含 `no_memory` 对照臂的三臂验证后才允许晋级，并保留一键 `rollback` 备份。

## 脱敏实战基线

本框架提炼自一次 14 形状稀疏注意力算子优化战役（纯 DSL 约束、独立线上评测）：

| 指标 | 数值 |
|---|---|
| 记录的机制实验总数 | 2,314 |
| 有实测收益的实验数 | 295（12.7%） |
| 评测脚本加固提交（7 个脚本） | 23 |
| 工作流规则修订次数 | 42 |
| 单个候选完整资格检查项 | 342 |
| 14 形状总耗时（基线 -> 冻结） | 643 us -> 231 us（2.8x） |
| 变异体最大绝对误差（`scale=0.125` vs `scale=1.0`） | ~0.0027（绕过 `atol=1e-2`） vs ~2.39（被拦截） |

7 次评测加固事件与 15 条工作流回写经验见 [docs/evaluator-hardening.md](docs/evaluator-hardening.md)。

## 文档索引

- [Agent 战役协议（`start` / `next` / `submit` / `result` / `finish`）](docs/agent-protocol.md)
- [离线安装包与编码代理接入指南](docs/codex-bundle.md)
- [外网顾问中继与弱模型护栏（`karsi-relay`）](docs/relay.md)
- [系统架构与判决数学](docs/architecture.md)
- [机器可读分层架构契约（`L0`–`L4`）](docs/arch-contract.json)
- [预算剪枝、早停与分派路由](docs/uq-pruning.md)
- [评测加固事件与回写经验](docs/evaluator-hardening.md)
- [Flash / C600 实战经验总结](docs/campaign-lessons-flash-c600.md)
- [关键架构决策记录](docs/decisions.md)

## 开源协议

[MIT](LICENSE)
