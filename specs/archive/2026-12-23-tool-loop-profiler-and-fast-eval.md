# Tool Loop, Profiler Feedback, KB Filtering, and Fast Eval

状态：已交付　日期：2026-12-23　时间预算：1 个会话

## 问题

`official_r3` 在 RX 7900 XTX 上以 711K token 达到 3.101x，仍低于 `aka` 3.586x，且 6 算子闭环耗时约 65 分钟。根因包括：`--use-tool-loop` 接线断路、`MaxToolTurns=3` 且无 GPU/Profiler 工具、`kb.go` 240 字符硬截断并混入 MACA 卡、`DialectThinkingObj` 忽略 `reasoning_effort`、搜索期冷启动子进程多、以及单 case `NOISY` 一票否决与总耗时和/几何均值错配。

## 目标

1. 放宽 KB/Brief/Profiler 预算并按 `ArchSpec`/backend 过滤无关硬件卡，修复 `thinking_obj` 思考强度透传。
2. 接通并武装 `--use-tool-loop`：支持 `quick_eval`、`profile_kernel`、`submit_candidate` 工具，通过回调注入保持 `docs/arch-contract.json` 的 `L0→L4` 严格下三角解耦。
3. 提速搜索与开发评测：支持搜索期常驻 `ResidentT2` / `Resident.Profile` 与全量 84-shape `fast_dev_eval.py`，同时保留独立进程 8-proc ABBA `confirmChampion`。
4. 对齐外环目标与稳定性：支持 `geomean` 口径、`NOISY` 定向补测与 `confirmChampion` 救援、`PrefixSession` 纯 PyTorch `root` 空扫拦截、`SlowFastPairs` 跨战役回退与 Optimization Dropout。

## 非目标

- 放宽 `confirmChampion` 的独立进程、L2 flush、种子偏移或反作弊门禁。
- 重写 Rust `crates/karsi-core/src/verdict.rs` 的统计判定核心。
- 在 Go 控制面中引入 Python 运行时依赖。

## 约束与必须保持的契约

- 架构契约：`docs/arch-contract.json` 的 `L0→L4` 分层、单 HTTP 出口（`internal/gateway`）、单探针边界（`internal/probe`）、单工具面（`internal/tools`）、单 PGID 隔离（`internal/proc`）、SQLite 表结构（`internal/store`）。
- MCP 工具契约：`internal/mcp/tool_defs_test.go` 保持通过（MCP 不注入 GPU 回调时不暴露 `quick_eval`/`profile_kernel`/`submit_candidate`）。
- CLI 配置契约：`cmd/kernel-agent-rsi/optimize_config_test.go` 要求所有新 flag 登记到 `flagToConfigField` 并保留 JSON 0/false 与 CLI 覆盖语义。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
| --- | --- | --- |
| `internal/tools` 通过 `QuickEvalFn`/`ProfileKernelFn` 回调接 GPU 与 `internal/profiler` | 保持 `L0→L4` 下三角零环依赖，不破坏 `arch_lint.sh` | 在 `internal/tools` 直接 import `search`/`adapter`：违反分层契约 |
| 搜索期支持可选 `ResidentT2`，`confirmChampion` 强制禁用 | 单候选省掉 ~10 次 Python/ROCm 冷启动，终审仍防状态污染 | 全局去掉冷启动隔离：破坏可信度与防作弊边界 |
| `kb.SearchWithOptions` 默认 1600 字符按查询相关度抽取段落 | 防止算子卡片被 240 字符腰斩，同时避免无关 backend 串台 | 把整个 `kb/` 全量塞进 system prompt：浪费上下文并引入 MACA 噪音 |
| `NOISY` 仅在通过独立 `confirmChampion` 后才晋升 | 既救回 `moe` 等 4/5 `GAIN` 候选，又守住统计防假阳性门禁 | 直接取消 `!a.HasNoisy` 检查：放过真实噪声候选 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `kb` / `brief` / `gateway` | P2 `tools` / `orchestrate` / CLI wiring | P3 `adapter` / `funnel` resident & `fast_dev_eval` | P4 `aggregate` / `archive` / `champion` / `dropout` |
| --- | --- | --- | --- | --- |
| 1 知识完整与思考控制 | X | | | |
| 2 可达多轮工具微循环 | X | X | | |
| 3 搜索与开发评测提速 | | X | X | |
| 4 目标对齐与无锁频救援 | | | X | X |

## 验收标准

1. 当使用 `ExcludeBackends: ["maca"]` 检索 `causal_conv1d`/`moe_topk_gating_softmax`/`mla_decode_attention` 时，系统返回完整对应算子条目且不含 `maca-*` 卡；`DialectThinkingObj` 在 `ThinkingLow` 时同时透传 `reasoning_effort`。验证：`go test ./internal/kb ./internal/brief ./internal/gateway`。
2. 当开启 `--use-tool-loop` 且未传自定义 `Proposer` 时，系统正常进入 `orchestrate` 多轮循环并支持 `lint_and_check_patch -> quick_eval -> profile_kernel -> submit_candidate`，且聚合 token/耗时遥测。验证：`go test ./internal/orchestrate ./internal/search ./cmd/kernel-agent-rsi`。
3. 当启用 `ResidentT2` 与 `ResidentWorker.Profile` 时，搜索期复用常驻进程并保留符合 `verdict.rs` 的冷刷协议，`confirmChampion` 仍强制走独立进程 8-proc ABBA。验证：`go test ./internal/adapter ./internal/funnel ./internal/search` 及 `winHome` 实测 `fast_dev_eval.py`。
4. 当启用 `ObjectiveMode: "geomean"`、`NOISY` 补测/救援、`root` 空扫拦截与 `EnableDropout` 时，行为符合设计且全仓门禁通过。验证：`go test -race ./internal/... ./cmd/...`、`cargo test`、`./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh` 及 `winHome` `moe_topk_gating_softmax` + `fused_add_rms_norm` 端到端 ABBA。

## 待决定

- 无（用户已授权全部设计并完成）。
