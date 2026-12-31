# 工具链闭环修复、评测控制面提速与代理上下文效率优化（第二季）

状态：实现中　日期：2026-12-31　时间预算：1 个会话

## 问题

`winHome` RX 7900 XTX 真实战役（`r4-r3-holdout`）与全仓审计暴露三类损耗：(1) 工具链与沙箱存在断裂——`campaign_finish --stop` 误杀在跑 `confirm` 致重跑 `355s`，托管模式 `campaign_next` 引导读取 `PreToolUse` 封禁目录，`wait_seconds` 三方上限不一，`--tool-policy forced` 与系统提示自相矛盾，`lint_and_check_patch` 与 `campaign_submit` 保护规则不对称，显式 `profile_cmd` 漏展开 `{artifact}`；(2) `fi_harness.py` 调用 `FastCertificate` 漏传 `cache_dir` 且重复克隆重算 `1.14 GiB` 参考解（单次提交耗 `105s`），`store.Open` 每次建表写 WAL，`karsi-core` 逐行跑 62 条正则；(3) `internal/gateway` 未获动态墙钟截止时间致 `tailWindow` 失效、流式中断缺字节计量，且多起点提示首行分叉破坏 KV 缓存共享。

## 目标

1. 修复 L0–L1 补丁缩进/分隔符/锚点块一致性、内联 Python 大纲识别、`memory` 验证器子进程回收及 `{artifact}` 剖析命令展开。
2. 弥合 L2–L4 工具链与会话断裂：对齐 `lint_and_check_patch` 与 `campaign_submit`、内联源码优先契约、`wait_seconds`、托管 `campaign_next` 与 `forced` 提示、保留在跑 `confirm`、分桶合成路由同尺度比较，以及 `internal/gateway` 剩余墙钟收尾降档、流式 `include_usage` 与中断计量。
3. 提速评测漏斗与控制面：接通 `FastCertificate` 跨进程磁盘缓存与 `t1-cache.json` 基线复用，按文件级预筛与字节扫描加速 `crates/karsi-core`（`lint_kernel`/`diag`/`leak-check`），消除 `internal/store` 重复 DDL/PRAGMA 与 `codeslice` 双重解析。
4. 提升代理效率并在真机闭环验收：重排多起点提示与快照实现共享静态前缀 KV 缓存命中，按首个真实模型响应事件错峰放行，通过 RX 7900 XTX 实测、Linux `-race` 与全门禁。

## 非目标

- 不新增或删改任何 CLI 子命令、可选 CLI Flag、MCP 工具名或 `internal/store` 的 SQLite `SchemaVersion`。
- 不改动算子数值容差阈值或放宽 `karsi-verify` 既有 `KP01`–`KP52` 静态检查语义。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与规范归属：子进程与原子写归 `internal/proc`，探针归 `internal/probe`，SQLite 存储归 `internal/store`，统一工具处理器归 `internal/tools`，唯一出站 LLM HTTP 与思考方言/计费归 `internal/gateway`，跨进程 GPU/Profile 槽位锁归 `internal/scheduler`，架构分类与 Rust IPC 归 `internal/verify`，加速比换算归 `internal/memory`。
- 所有发现按 `REVIEW.md` 登记入 `docs/defect-classes.json` 并过 `C20`；实验报告遵守四项对照门禁并通过 `research-report-audit.py` 与原生 `leak-check`（0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `FastCertificate` 复用已算 `ref["A"]` 并按 `ref_disk_dir`/`ref_dir` 落盘缓存区间 | 消除每次提交与隔离进程重复运行 FP32/FP64 参考解的 `~95s` 开销，且保持首次认证数学等价 | 关闭 `KARSI_CERTIFIED_CHECK`：丧失 1-ULP 偏置与步长漏乘检出能力 |
| `campaign_finish(stop=true, abandon=false)` 仅终止未完搜索草稿，保留在跑 `confirm` | 防止外层收尾或超时重试反复杀死耗时超单次等待窗口的 `confirm` 造成活锁 | 全局无限拉长 MCP 单次阻塞等待：会导致客户端 stdio 超时断连 |
| 向 `internal/gateway` 注入动态剩余净墙钟截止时间并在 `replyObserver` 累计流式增量字节 | 使收尾窗口自动切 `effort=medium` 并在超时中断时保留可区分的下界计量证据 | 临近墙钟关闭思考：违反思考常开（medium/high）项目铁律 |
| 将 `{campaign}` 与多起点 `structureSeed` 移至用户提示与快照末尾，错峰等待首条模型响应事件 | 让多 Worker 共享完整静态前缀 KV 缓存，避免被 CLI 启动横幅提前放行 | 新增 CLI 缓存开关参数：违反零新增参数收敛原则 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0–L1 补丁与适配器基础修复 | P2 L2–L4 工具面、网关与收尾闭环 | P3 漏斗缓存、Rust 核与 SQLite 提速 | P4 前缀共享错峰与真机战役验收 |
|---|---|---|---|---|
| 1 L0–L1 基础契约修复 | X | | | |
| 2 L2–L4 工具与网关闭环 | X | X | | |
| 3 评测与控制面性能提速 | X | X | X | |
| 4 代理效率与真机验收 | X | X | X | X |

## 验收标准

1. 当提交偏移缩进 Python 补丁、C++14 数字分隔符、带锚点块多块补丁、无落盘路径内联源码及显式 `{artifact}` `profile_cmd` 时，系统全部零损处理且 `memory.Store.Close()` 零残留 `karsi-verify` 子进程。验证：`go test ./internal/patch/... ./internal/tools/... ./internal/memory/... ./internal/adapter/... ./internal/mcp/...`。
2. 当托管模式运行 `campaign_next`、`--tool-policy forced`、`campaign_finish --stop`（含在跑 `confirm`）及经 `internal/gateway` 转发近墙钟流式请求时，系统零沙箱违规提示、保留在跑 `confirm`、触发 `wall_tail` `effort=medium` 且流式请求自动附带 `include_usage` 与中断增量记录。验证：`go test ./internal/gateway/... ./internal/search/... ./cmd/kernel-agent-rsi/...`。
3. 当运行同会话 4 轮交替 ABBA 控制面基准与 `winHome` RX 7900 XTX `mla_paged_decode` 候选复测时，`karsi-verify` `lint_kernel`/`leak-check`、`store.Open` 及单次候选 T1 评测延迟均实测下降。验证：4 轮 ABBA 计时脚本与 `winHome` 实测日志。
4. 当完成全部改动并在 `winHome` RX 7900 XTX 运行 `glm-5.3` 留出集自治战役及 `meowboxjp` Linux `-race` 时，`make check`、`make test`、Linux `make test-race`、`campaign audit`（11/11）与数据集增量同步全部通过。验证：全门禁输出、战役账本与 `sync_github_dataset.sh`。

## 待决定

- 真机验证载体：因 `px` N260 当前承载常驻 `llama-server`（70% 占用），真机 GPU 实验在空闲的 `winHome` RX 7900 XTX 上执行，Linux `-race` 放 `meowboxjp`（按默认值执行）。
