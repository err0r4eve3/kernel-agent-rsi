# Token 效率、前缀缓存与编排器模式优化（v3 / v3.1）

状态：已交付　日期：2026-12-22　时间预算：1 个会话

## 问题

v2 闭环（`opt-mla-v2-1222-0324`）总耗时 `528.22 s`，存在三处瓶颈：
1. `prefix_cache_hit_pct` 由 v1 的 `76.65%` 降至 `52.05%`（`ParentSource` 随冠军切换重建 prompt，且同会话切换 `reasoning_effort` 击穿 KV 缓存）。
2. 失败的 Planner 调用未计入遥测且消耗外层 `Budget`；`ReplanOnGainPct` 误用总收益而非增量收益触发频繁重规划。
3. T2 逐 case 独立启动 Python 进程（4 cases × 8 slots = 32 进程），`T1Resident` 未与 T2 共享 Triton 缓存。

## 目标

1. 用不可变 `[system, root]` 锚定的追加式 `PrefixSession` + 独立会话头 + 可选 `--disable-thinking`，最大化 KV 前缀缓存命中（微探针 ≥ 97%，真实闭环诚实分报全量与热轮命中率）。
2. 修复 Plan-Execute 失败计账、增量重规划与冷却逻辑，支持 `plan-execute` / `pipelined` / `sequential` 三种编排模式同口径对比。
3. 引入 `bench-multi` / `check-multi` 多 case 隔离合批（保留每 ABBA 槽独立进程组、256 MB 冷刷与新鲜复测），并将 `T1Resident` 接入共享 Triton 缓存。

## 关键决策

| 决策 | 理由 |
|---|---|
| `PrefixSession` 追加式会话 + 仅在模型/方言/思考强度全一致时共享 | OpenCode Go 微探针实证：同设置追加 `28` token 命中 `98.78%`，切换思考直接归零 `0.00%` |
| `OpenAICompatProposer` 支持 `ThinkingDialect`、HTTP 400 自动剥离与失败调用遥测保留 | 兼容托管与内网 LiteLLM 网关，杜绝隐藏耗时与 token |
| `bench-multi` 保持每 ABBA 槽独立进程组 | 4 cases 耗时降至 `5 s`，不削弱 T2 隔离与 Rust Bonferroni 统计判决 |
| 允许纯 Go `modernc.org/sqlite`（不改动并行代理未提交文件） | 保持与当前 `go.mod` 及并行代理工作区一致 |

## 验收结果（已验证）

- `make test`、`make test-race`、`make check`（`leak-check` `245` 文件 `0` 命中）全部通过。
- winHome RX 7900 XTX 实测：`v3.0 arm3` `wall_sec = 223.72 s`（`+66.74%` confirmed，`40.52 s` overlap）；`v3.1 arm1`（双模型）`261.87 s`（`+64.33%` confirmed，Executor 热轮命中 `93.00%`）；`v3.1 arm3`（全关思考 `pipelined`）LLM 总耗时 `19.76 s`、总输出 `990 tokens`、热轮命中 `94.18%`。
- 详见 `scratch/2026-12-22-token-v3/report.md`。
