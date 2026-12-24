# C600 真机轨迹暴露的评测、剖析与轮询缺陷修复

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 45–75 分钟）

## 问题

C600 真机战役（9 场会话、29 次提交）暴露 7 项底座与知识库缺陷：`profile_analyze` 遇 Go 空切片报 Rust `invalid type: null, expected a sequence` 且不解析 `mxprof-report/v1` 与失真计数器；`arch_spec` 峰值被单波探针低估 4 倍（`SoL > 105%`）无告警；`funnel` 硬编码 `256 MiB` 刷缓存与 KB `2 MiB` L2 规范矛盾且 KB 误强制 `MACA_SMALL_PAGESIZE_ENABLE=1`；`quick` 跨进程复用慢态缓存控制组致假阳性风暴；`campaign_sweep` 同步超 120s MCP 限制且 `campaign_finish` 缺 `wait_seconds`；`audit-trajectory` 把 worker 墙钟误标为 GPU 利用率并对无冠军单形状战役误推分桶合成。

## 目标

1. `crates/karsi-core` 与 `internal/verify` 兼容 `analyze_profile` JSON `null` 序列/映射，并在观测吞吐超 `arch_spec` 峰值 `105%` 时输出 `arch_spec_ceiling_underestimated` 告警。
2. `internal/profiler` 支持 `mxprof-report/v1` MCPTI JSON 解析与读写守恒/零张量管线计数器告警，`internal/funnel` 按 `ArchSpec.L2CacheBytes` 自适应计算 `4×L2`（夹逼 `[8 MiB, 256 MiB]`）刷缓存容量，且 `kb/maca-toolchain-and-arch-tuning.md` 移除全局 `MACA_SMALL_PAGESIZE_ENABLE=1` 教条并补满秩权重门禁提示。
3. `internal/datarsi` 修正无接受冠军/单形状战役的 `ChampionSubmissionID` 与分桶合成误报并区分评测槽位占空比，`internal/tools` 为 `campaign_finish` 与 `campaign_sweep` 补齐 `wait_seconds` 参数。
4. `internal/search` 接入 L2 自适应 `FlushBytes`，在冷进程 `quick` 命中缓存基线 `PASS_FASTER` 时同锁复测 `control` 拦截跨进程漂移假阳性，并为 `Sweep` 与 `Finish` 施加 `≤90s` 时间预算防 MCP 120s 超时。

## 非目标

- 将沐曦内部源码、未公开硬件参数或机密实测数据写入公开仓库。
- 修改 `internal/gateway` 出站 HTTP 客户端或 `internal/store` SQLite 表结构。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层契约：工具参数定义收口在 `internal/tools`，探针边界保持在 `internal/probe`，持久化与表 schema 边界保持在 `internal/store`（本次不改表结构），未提供 `L2CacheBytes` 时 `FlushBytes` 保持 `256 MiB` 向后兼容。
- 仓库内所有改动须通过 `cargo test`、`go test`、`go test -race`、`arch_lint.sh`、`real_boundary_audit.sh` 与 `leak-check`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `FlushBytes <= 0` 时按 `clamp(4*L2, 8 MiB, 256 MiB)` 自适应，无 L2 时回退 `256 MiB` | 消除 `2 MiB` L2 卡上 `256 MiB` 刷缓存引发的耗时膨胀与 KB 矛盾，同时保持旧测试兼容 | 全局改死 `8 MiB`：在大 L2（`64–96 MiB`）GPU 上刷不净缓存 |
| 非 `resident` 路由 `quick` 判 `PASS_FASTER` 且基线来自旧缓存时，同锁立刻复测 `control` | 只对疑似胜出候选多跑 1 次已编译基线，零额外开销挡住跨进程双峰假阳性 | 每次 `quick` 都重测基线：把所有慢候选与编译失败后的筛查成本翻倍 |
| `campaign_sweep` 按 `wait_seconds`（默认 `90s`）截断试验循环并返回已验最优部分结果 | 留出 `30s` 余量避开 Codex `120s` MCP 硬超时，保留已完成试验成果 | 无限同步跑满 24 轮：在编译型后端必触发 MCP `120s` 超时丢弃全部结果 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `crates/karsi-core` + `internal/verify` 剖析容错与峰值失准告警 | P2 `internal/profiler` + `internal/funnel` + `kb/` MCPTI 守恒、L2 刷缓存与 KB 修正 | P3 `internal/datarsi` + `internal/tools` 轨迹审计修正与工具等待参数 | P4 `internal/search` 同锁 `quick` 复核、L2 刷缓存接线与 `Sweep`/`Finish` 限时 |
|---|---|---|---|---|
| 1 剖析 `null` 容错与峰值失准告警 | X | | | |
| 2 MCPTI 守恒校验、L2 自适应刷缓存与 KB 修正 | X | X | | |
| 3 轨迹审计去误报与工具等待参数 | | | X | |
| 4 同锁 `quick` 防假阳性与 `Sweep`/`Finish` 防超时 | X | X | X | X |

## 验收标准

1. 当向 `karsi-verify analyze_profile` 传入含 `null` 数组的 JSON 或吞吐超 `peak_gflops` `105%` 的记录时，调用零报错返回且 `warnings` 含 `arch_spec_ceiling_underestimated`。验证：`cargo test --workspace && go test ./internal/verify/...`。
2. 当解析 C600 `mxprof-report/v1` 失真计数器 JSON 或在 `L2CacheBytes = 2 MiB` 下初始化冷计时 `ScreenConfig` 时，剖析报告产出 `mcpti_unmapped_or_skewed_l2_write` / `mcpti_zero_tensor_pipe_counters` 告警，`FlushBytes` 自动设为 `8 MiB`，且 `kb/maca-toolchain-and-arch-tuning.md` 不再要求全局开启 `MACA_SMALL_PAGESIZE_ENABLE=1`。验证：`go test ./internal/profiler/... ./internal/funnel/... ./internal/kb/...`。
3. 当对无接受冠军的单形状战役账本运行 `AuditCampaignTrajectories` 时，`ChampionSubmissionID` 为空且不推荐 `per-shape-regression-or-synthesis`，`campaign_finish` 与 `campaign_sweep` 工具 schema 暴露 `wait_seconds`。验证：`go test ./internal/datarsi/... ./internal/tools/...`。
4. 当冷路由 `quick` 遇陈旧慢态基线缓存时，系统同锁重测 `control` 消除伪 `PASS_FASTER`；当 `campaign_sweep` 单轮耗时接近预算时，在限时内优雅返回 `timed_out_partial=true` 与已验最优候选。验证：`go test ./internal/search/... ./internal/mcp/...`。

## 待决定

- 已定（按默认值执行）：C600 专用满秩 FP8 校验与极速转换算子修复包输出至本地会话目录，不进入公开仓库。
