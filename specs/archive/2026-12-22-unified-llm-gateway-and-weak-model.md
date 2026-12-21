# 统一 LLM 网关、工具面与弱模型双模编排

状态：已交付　日期：2026-12-22　时间预算：2 个会话

## 问题

内网经 LiteLLM 接入又慢又弱的 `deepseek-v4.1-flash` 与 `glm-5.3`（具体网关参数未知），当前协议与关思考逻辑耦合在 `internal/search/proposer.go`，未经过 `internal/gateway`；`karsi-relay` 未透传慢模型参数且护栏只认逐字匹配；弱模型无法把 `lint`/`codeslice` 当工具调用；缺少双模型编排与终端监控界面。OpenCode Go 实测（14 次调用，`scratch/2026-12-22-weak-model-probe/report.md`）已验证：现行混发关思考字段对 `deepseek-v4.1-flash` 未归零（14 vs `thinking.disabled` 的 0），单轮 JSON `edits`（`max_tokens=1000`）因思考吃光预算 0/2 失败，而挂接 `lint_and_check_patch` 工具微循环在 Turn 2 达 2/2 通过（6→0 个 warp64 错误，DeepSeek 缓存命中 93.1%）。

## 目标

1. 建立严格下三角 5 层依赖矩阵（`L0 核心 -> L1 internal/tools -> L2 internal/gateway -> L3 编排 -> L4 入口`），零逆向或跨层依赖。
2. 扩展 `internal/gateway` 为统一 LiteLLM 兼容 LLM 网关：支持角色别名路由、每模型思考方言与粘滞会话头、HTTP 400 不支持参数自动剥离缓存、SSE 思考上限/复读熔断、长度截断降级关思考重试、每模型并发信号量（默认 1）与凭据隔离。
3. 抽离 `internal/tools` 统一工具面（`lint_and_check_patch`、`code_slice`、`diag_compiler`、`closed_index`、`screen --compile-only`），供内部有界微循环（≤3 轮）与 `internal/mcp`（内网 `codex` CLI）共用。
4. 落地双模型确定性状态机编排（初提/快修/跨模型接力修错），并修复 `relay` 护栏空白匹配失配与修复轮 `arch.Seen` 去重漏洞。
5. 提供零依赖终端监控看板 `karsi-ctl watch`（读 SQLite/队列并支持非侵入排队控制），与内网 `codex` CLI + MCP 双轨共存。

## 非目标

- 引入 Python、CGO 或重型 TUI 第三方依赖（保持 `CGO_ENABLED=0` 静态构建）。
- 实现双模型自由多轮聊天式协商或无轮次上限的开放 ReAct 循环。
- 在并行代理合入前修改其 30+ 个未提交在改文件（`specs/archive/2026-12-22-review-fixes-and-real-data.md` 等）。

## 约束与必须保持的契约

- 零 Python 与 `CGO_ENABLED=0` 静态单二进制（读自 `Makefile`、`specs/2026-12-22-google-stack-absorption.md`）。
- 兼容现有 `internal/gateway` AX 凭据隔离测试、`karsi-ctl`/`karsi-relay` CLI 与 `optimize-config.slow-llm.json`（读自 `internal/gateway/gateway_test.go`、`docs/relay.md`）。
- 严禁在代码、日志、报告中打印或提交任何 API Key、真实主机名或私有硬件参数。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 统一扩展 L2 `internal/gateway`（LiteLLM 适配+熔断+路由） | 彻底解耦后端差异，忘掉 LiteLLM 配置也可自动剥离 400 参数 | 在 `search/proposer.go` 与 `relay` 各打补丁：协议逻辑继续分叉 |
| 抽离 L1 `internal/tools` 共用工具面 + ≤3 轮有界微循环 | 实测工具闭环 2/2 vs 单轮 0/2；同一实现同时服务 `optimize` 与 MCP | 仅在 `internal/mcp` 暴露：闭环 `optimize` 弱模型仍只能盲写 |
| 双模型确定性状态机（初提→快修→跨模接力） | 避免弱模型自我循环和自由聊天放大幻觉、延迟 | 多 Agent 自由群聊：慢模型下墙钟时间与出错率失控 |
| `karsi-ctl watch` 轻量看板 + 内网 `codex` MCP 双轨 | 8h 长跑需要非侵入监控，Day-0 探索需要交互式 CLI | 单一重型 TUI 或全靠 `codex` 长跑：前者依赖重，后者难无人值守 |

## 验收标准

1. 当运行包依赖图检查时，`L0→L4` 严格满足下三角约束（下层不 import 上层，`L3/L4` 不直发 LLM HTTP）。验证：`go list -f '{{.ImportPath}} -> {{.Imports}}' ./internal/...` 无违规边。
2. 当模拟 LiteLLM 对某参数返回 HTTP 400、`reasoning_content` 发生 n-gram 复读或 `finish_reason=length` 正文为空时，网关自动剥离参数并缓存能力、熔断复读并触发关思考降级重试，且每模型并发不超过上限。验证：`go test -race ./internal/gateway/...`。
3. 当弱模型在有界微循环内提交含缩进偏差或 warp64 违规的补丁时，`internal/tools` 的 `lint_and_check_patch` 返回结构化匹配/保护区/`KP01-KP15` 诊断并在 ≤3 轮内收敛为通过；`internal/mcp` 复用同一处理器。验证：`go test -race ./internal/tools/... ./internal/mcp/...`。
4. 当主提案模型连续失败或编译/数值报错时，双模型编排器按状态机切换至修复/接力模型，并在超过最大轮次后失败换卡。验证：`go test -race ./internal/orchestrate/...`。
5. 当运行 `karsi-ctl watch --once` 指向测试 SQLite/队列时，输出包含活跃角色、模型耗时/缓存命中、护栏拒绝计数与队列状态的紧凑文本看板且无第三方 TUI 依赖。验证：`go test ./cmd/karsi-ctl/...` 且 `CGO_ENABLED=0 go build ./cmd/karsi-ctl`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 零冲突独立包：L1 `internal/tools` + L2 `internal/gateway` 统一客户端/方言/400 剥离/思考熔断/信号量/路由 | 1, 2, 3（工具部分） |
| M2 | 双模型状态机 `internal/orchestrate` + `karsi-ctl watch` 看板 | 4, 5 |
| M3 | 并行代理合入后接线 `internal/search`、`internal/relay`、`internal/mcp` 并清除旧 HTTP 耦合 | 1–5 |

## 待决定

- 已定：逻辑角色同时支持异构双模型（`glm-5.3` + `deepseek-v4.1-flash`）与同模型双思考强度（`high`/`enabled` vs `off`/`low`），统一由 L2 `RoleProfile` 配置。
- 已定：弱模型默认编辑协议原生 `tools` 优先（实测 2/2），不支持工具的端点回退“轻头 + 裸 `SEARCH/REPLACE`”。
- 已定：8h 长跑用 `optimize` + `karsi-ctl watch`，Day-0 探索/人工排错用内网 `codex` CLI 挂 `mcp` 并指向 L2 网关。
- 已定：先启动零冲突 M1+M2（独立包与 `karsi-ctl watch`，不碰并行代理在改文件），M3 等并行代理合入后再接线。
