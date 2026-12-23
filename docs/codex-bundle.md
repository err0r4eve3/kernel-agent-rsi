# 离线安装包：接入 Codex、Claude Code 和其他编码代理

压缩包面向没有外网、Docker 和编译工具链的容器。编码代理负责写内核，本项目负责选方向、评测、复测和记账。

## 安装

```bash
tar -xzf kernel-agent-rsi-<ver>-linux-amd64.tar.gz
cd kernel-agent-rsi-<ver>-linux-amd64
./install.sh --adapter-spec /path/to/adapter-spec.json
```

适配器告诉引擎怎样编译、校验和计时你的内核，所以安装时必须指定。还没有适配器时，先照 `examples/` 里的样例写一份：CUDA 用 `cuda_adapter`，MACA 用 `maca_adapter`，Triton 用 `flashinfer_trace_adapter`，C 用 `c_cpu_adapter`。也可以传 `--adapter-later`，之后由代理在 `campaign_start` 里给出 `adapter_spec`。

| 参数 | 作用 |
|---|---|
| `--client codex`、`claude`、`other` | 选择客户端，可重复。默认装 Codex；存在 `claude` 命令时也装 Claude Code |
| `--project-dir <目录>` | 把 skill 也装进这个项目 |
| `--in-place` | 直接使用解压目录，不拷贝 |
| `--prefix <目录>` | 安装目录，默认 `~/.local/share/kernel-agent-rsi` |
| `--no-mcp`、`--no-skill`、`--skip-verify` | 跳过对应步骤 |

各客户端的接入位置：

| 客户端 | MCP | skill |
|---|---|---|
| Codex | `~/.codex/config.toml`，改前备份为 `config.toml.bak.karsi` | `~/.agents/skills/` |
| Claude Code | 用户级，由 `claude mcp add` 写入 | `~/.claude/skills/` |
| Antigravity、Gemini CLI 等 | 把 `~/.local/share/kernel-agent-rsi/mcp.json` 的内容加进客户端的 MCP 设置 | `~/.agents/skills/`，客户端不读这个目录时手工拷贝 |

## 开始一场战役

由人锁定基线、case 和预算。开始后，这些设置和评测脚本都不能再改：

```bash
kernel-agent-rsi campaign start --baseline kernel.cu --adapter-spec adapter-spec.json --cases 1,2,3 --max-submissions 40 --max-wall-seconds 28800
```

然后在同一目录打开代理，发一句话：

```text
用 kernel-agent-rsi skill 继续当前战役，直到预算用完，最后汇报 campaign_finish 给出的提速。
```

让代理自己开始也可以，把基线路径、case 和预算写进这句话。战役数据在当前目录的 `.karsi-campaigns/`，用环境变量 `KARSI_CAMPAIGN_ROOT` 改位置。

## 无人值守

```bash
kernel-agent-rsi campaign run --agent codex --workspace ./work
```

启动器拉起代理。会话结束、崩溃或断流后，它用新会话接着跑，预算累计计算；预算用完后复测冠军并输出报告。`--agent claude` 同理。其他代理用 `--agent custom -- <命令> {prompt} {mcp_config}`。每个会话的日志和 token 用量在 `.karsi-campaigns/<战役>/sessions/`。

Codex 只把 `HOME`、`PATH` 等少数环境变量传给 MCP 服务。安装脚本已在 `env_vars` 里放行常见的显卡与工具链变量；你的工具链还需要别的变量时，把名字加进 `~/.codex/config.toml` 的这一项。`campaign run` 会自动放行全部非密钥变量。

## 内网慢模型

Codex 不认识自部署模型时，会用很小的默认上下文并反复压缩；端点吐字慢时，会因流式空闲超时退出。在 `~/.codex/config.toml` 里写明这几项，数值按你的模型改：

```toml
model = "glm-5.3"
model_provider = "litellm"
model_context_window = 200000
model_auto_compact_token_limit = 160000

[model_providers.litellm]
name = "litellm"
base_url = "http://<litellm 地址>/v1"
env_key = "LITELLM_API_KEY"
wire_api = "responses"
stream_idle_timeout_ms = 600000
stream_max_retries = 10
request_max_retries = 6
```

2026-12-23 用同类模型在 C 样例上各试 25 分钟：GLM-5.3 写出了结果正确的内核，没有提速；DeepSeek-Flash 没有写出候选。模型写不出候选时，改用单轮模式 `kernel-agent-rsi optimize --config <配置>`。

## 常见问题

- **代理会话断了，评测还在吗？** 在。评测由独立进程执行，新会话调用 `campaign_next` 就能看到结果。
- **为什么列表里没有 `screen`？** 默认只开放战役、知识库、硬件和 profile 工具，避免绕过账本。需要全部工具时，给 `mcp` 加 `--tools all`。
- **成绩变成 `void`？** 评测期间有封存文件被改动，`reason` 会写出文件名。恢复原文件后重新提交，这次不扣预算。
- **提示 `command not found`？** 执行 `export PATH="$HOME/.local/bin:$PATH"`。
- **需要外网强模型帮忙规划？** 用随包的 `karsi-relay` 脱敏中继，见 `docs/relay.md`。

安装包内容见 `MANIFEST.json`，文件校验和见 `SHA256SUMS`。
