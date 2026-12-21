# Token 效率、双模型编排与闭环速率优化

状态：已交付　日期：2026-12-22　时间预算：1 个会话（约 2–4 小时，估计）

## 问题

基于 `opt-mla-1222-0251` 实测（总耗时 `1049 s`：LLM 等待约 `462 s`，GPU 评测约 `587 s`）。
- Token 与低 TPS：`it03-r0` 单次输出 `9150 tokens` 仅改 20 行；`repair > 0` 跳过 `arch.Seen` 导致 `it02-b1-r1` 与 `root` 同源却跑完 `86 s` T2；`autotune.go` 未透传 `LintPolicy` 使 4 个零 LLM 试验全在 T0 被拒；`StaticPrefix` 与 `Brief` 重复注入 KB（前缀缓存命中 `76.65%`）；内部 GLM-5.3（medium）与 DeepSeek-Flash（high）极慢且缺类似 Antigravity 的 Plan-Execute 双模型/双思考强度编排。
- 速率侧：每次 `RunScreen` 独立建 `caches/` 重复编译 `control` 与算 ref（约 `20–25 s`/候选，估计）；`profile_cmd` 缺 `--cache-dir` 重复 JIT；`PrefetchDepth=1` 容量 1 缓冲通道导致双倍陈旧；`cmdOptimize` 未接 `T1Resident`；`target_cases` 全覆盖或 batch 时禁用了 T1 早停。

## 目标

1. 同 4-case FlashInfer MLA 6 轮闭环总耗时较 `1049 s` 下降 ≥ 40%（估计 `400–600 s`），不降低 T2 隔离与统计严格度。
2. 提供 Antigravity 风格 Plan-Execute 双模型/双思考强度编排器（支持 GLM-5.3 / DeepSeek-Flash 低 TPS 场景），并提升 APC 前缀缓存命中率（目标 ≥ 85%）。
3. `SlowLLMTelemetry` 输出完整 token、耗时与编排拆分（`total_input_tokens`、`total_cached_tokens`、`total_output_tokens`、`total_llm_ms`、`total_eval_ms`、`tokens_per_valid_candidate`、`wall_sec`、`planner_calls`、`executor_calls`、`replan_count`）。

## 非目标

- 削弱 T2 独立进程隔离（ABBA/BAAB 每槽仍独立进程）、取消冠军新鲜复测或改写 Rust 统计判决逻辑。
- 接入 vLLM 约束解码（`guided_json` / `xgrammar`）。
- 改动另一并行代理的 `google-stack-absorption` 代码或 `.claude/`。

## 约束与必须保持的契约

- 保持 `kernel-agent-rsi-paired/v1`、`karsi-ipc/v1`、`karsi-propose/v1` 及 `adapter.ResidentWorker` JSON-lines 协议向后兼容（读自 `internal/funnel/funnel.go`、`internal/adapter/resident.go`、`internal/search/proposer.go`）。
- Go 控制面保持零 Python、零 CGO、零外部依赖（读自 `go.mod`、`Makefile`）；`make test`、`make test-race`、`make check`（`leak-check` 0 命中）全绿。
- 保留另一并行代理在工作区的所有未提交改动。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 跨 screen 共享 `SharedCacheRoot`（`flock` + 键隔离） | 复用 `control` 编译/ref/check，确认复测因 `seed+7919` 自动重算 | 每 screen 独立缓存：重复浪费约 `20–25 s`/候选 |
| Plan-Execute 双模型/双强度编排器（共享同一不可变前缀） | 强/慢模型按 horizon 规划多步，快/低思考执行器逐条落地，且同端点共享 KV 前缀 | 单模型全轮 high 思考：慢模型低 TPS 下单轮耗时极高 |
| `Brief` 去重 KB + 基线 profile 入 `StaticPrefix` + 修复仅尾部追加 | 最大化 APC 字节级前缀一致，目标命中 ≥ 85% | 动态段落插在开头：击穿 KV 缓存 |
| `PrefetchDepth` 容量 `PrefetchDepth - 1` + Python `ApplyParamOverrides` | 精确 1 步重叠，并让 Triton 旋钮走零 token 自动调优 | 维持 `cap = PrefetchDepth`：双倍陈旧浪费预算 |

## 验收标准

1. 当同一战役评估多个候选时，系统通过 `SharedCacheRoot` 复用 `control` 编译/ref/check 并向 `profile_cmd` 透传 `{cache_dir}`，冠军复测（`seed+7919`）独立生成 ref/check。验证：`go test ./internal/funnel ./internal/search` 通过。
2. 当修复轮次产出已见源码或候选带 `tune_space`（含 Python/Triton 旋钮）时，系统拦截重复源码、透传 `LintPolicy` 给 `RunAutotune`，并支持 Python `ApplyParamOverrides`。验证：`go test ./internal/patch ./internal/search` 通过。
3. 当启用 Plan-Execute 编排器、`PrefetchDepth=1`、`SkipKB` 与截断批量 JSON 恢复时，系统按计划执行、遇连续失败或显著收益自动重规划，并记录完整 token/耗时/编排遥测。验证：`go test ./internal/brief ./internal/search` 通过。
4. 当在 winHome 7900 XTX 上以相同基线（`mla_decode_gpt5.py`、cases `6,10,21,40`、`budget=6`、`deepseek-v4.1-flash`）复跑闭环时，总耗时较 `1049 s` 下降 ≥ 40%、`autotune` 不再因缺 `LintPolicy` 被 T0 拒绝、前缀缓存命中提升并输出同口径对比报告。验证：winHome 实跑 `optimize-summary.json` 与报告。

## 待决定

- 已定：在 `fi_harness.py` 增加常驻 T1 worker（`resident` 子命令，仅用于 T1 快筛，T2 保持每槽独立进程）。
- 已定：OpenCode Go / DeepSeek 闭环测试设置 `--thinking-budget 3072 --repair-thinking-budget 1536`。
- 已定：改完后在 winHome 7900 XTX 跑一轮同预算（`budget=6`）实机前后对照验收。
