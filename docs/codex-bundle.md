# kernel-agent-rsi 离线发布包（Codex CLI 开箱即用）

本压缩包专为内网隔离容器（无外网、无 Docker、无 Go/Rust 工具链）设计：解压后运行一次 `./install.sh`，即可把全部静态二进制、知识库、经验文档、模板、Skill 和 MCP 服务挂载到 Codex CLI。

## 压缩包内容

| 路径 | 内容 |
|---|---|
| `bin/` | 5 个静态二进制：`kernel-agent-rsi`、`karsi-verify`、`karsi-ctl`、`karsi-relay`、`karsi-rsi`（零 Python、零 CGO；Linux 为 musl 静态链接） |
| `kb/` | 全量只读知识库卡（19+ 张：MACA/C600、warp64、FlashMLA Split-KV/LSE、CSA/HCA、反作弊、Kernel Zoo） |
| `docs/` | 完整经验文档（`campaign-lessons-flash-c600.md`、`evaluator-hardening.md`、`relay.md`、`agent-protocol.md`、`architecture.md`、`uq-pruning.md`、`decisions.md`） |
| `templates/` | 战役启动模板（`AGENTS.md`、`CANDIDATES.md`、`NOTES.md`、`EXPERIMENTS.tsv`、`policy.json`） |
| `skills/kernel-agent-rsi/` | Codex Skill，安装时自动在 `references/` 下挂载 `kb/`、`docs/`、`templates/`、`examples/` 与本手册 |
| `examples/` | 真实适配器与 playbook 模板（`maca_adapter`、`cuda_adapter`、`flash_mla_playbook`、`profilers`、`c_cpu_adapter`、`adapters`） |
| `install.sh` | 纯 POSIX `sh` 一键安装脚本（装二进制 + 装 Skill + 注册 Codex MCP + 离线自检） |
| `MANIFEST.json` / `SHA256SUMS` | 版本、平台、知识库卡片清单与文件校验和 |

## 一键安装

```bash
tar -xzf kernel-agent-rsi-<ver>-linux-amd64.tar.gz
cd kernel-agent-rsi-<ver>-linux-amd64
./install.sh
```

常用参数：

- `./install.sh --in-place`：不拷贝，直接从当前解压目录挂载二进制、知识库、Skill 和 MCP
- `./install.sh --prefix "$HOME/opt/karsi"`：自定义安装目录（默认 `$HOME/.local/share/kernel-agent-rsi`）
- `./install.sh --project-dir /path/to/kernel-repo`：额外把 Skill 安装到项目 `.agents/skills/kernel-agent-rsi`
- `./install.sh --no-mcp` / `--no-skill` / `--skip-verify`：按需跳过对应步骤

安装脚本会自动：
1. 把 5 个二进制链接到 `$HOME/.local/bin`（若不在 `PATH`，会在结尾打印 `export PATH=...` 提示）；
2. 把 Skill 安装到 `$HOME/.agents/skills/kernel-agent-rsi`，并在 `references/` 下挂好 `kb/`、`docs/`、`templates/`、`examples/`；
3. 注册 Codex MCP 服务器 `kernel-agent-rsi`（优先调 `codex mcp add`，没有 `codex` 命令则幂等写入 `${CODEX_HOME:-$HOME/.codex}/config.toml` 并备份原文件）；
4. 脱离源码和包目录执行 `selftest` 与 `kb list`，验证离线知识库自动发现生效。

## 发给 Codex CLI 的第一条开跑指令

安装完成后，在你的算子仓库里直接把下面这段话发给 Codex CLI：

```text
请先使用 kernel-agent-rsi skill 和 MCP 工具完成初始化：
1. 运行 `kernel-agent-rsi selftest`、`kernel-agent-rsi kb list` 和 `kernel-agent-rsi probe --host` 检查环境。
2. 用 `kb_search` 或 `kernel-agent-rsi kb search --query "maca warp64 split-kv"` 查阅相关优化与硬件约束卡片，必要时读 skill 的 `references/docs/campaign-lessons-flash-c600.md`。
3. 检查当前算子仓库的构建、正确性校验与测速入口，参考 `references/examples/`（MACA 用 `maca_adapter`，CUDA 用 `cuda_adapter`）生成本项目的 `adapter-spec.json`，不要编造硬件参数或放宽容差。
4. 先把当前基线按单变量漏斗跑通一次 `screen`（T0 lint -> T1 -> T2），汇报瓶颈与下一步候选。
```

## 内网脱敏中继（可选）

如果内网模型需要外网强模型协助规划假设卡，可用随包自带的 `karsi-relay`：

```bash
karsi-relay serve --queue relay/queue.json --config <optimize-config.json> --summary <out>/optimize-summary.json
```

详细用法见 `docs/relay.md`（安装后位于 `~/.local/share/kernel-agent-rsi/docs/relay.md`）。

## 常见问题

- **不在仓库根目录也能查知识库吗？** 可以。CLI 和 MCP 会按 `--kb-dir` → `$KARSI_KB_DIR` → `./kb` → 可执行文件同级/上级 `kb/` 顺序自动发现。
- **需要手动设置 `KARSI_VERIFY_BIN` 吗？** 不需要。`kernel-agent-rsi` 会在可执行文件同级目录自动找到 `karsi-verify`；`install.sh` 也会在 MCP 配置里显式写好 `KARSI_HOME`、`KARSI_KB_DIR`、`KARSI_VERIFY_BIN`。
- **提示 `kernel-agent-rsi: command not found`？** 把 `$HOME/.local/bin` 加入 `PATH`，或重新执行 `export PATH="$HOME/.local/bin:$PATH"`。
