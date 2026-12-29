# CUDA/MACA 算子精确计时与战役预算并集记账

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

近期实验暴露算子测速与战役预算两套计时器均存在水分：N260 套件与模板仍在采样窗前做脏写 `cudaMemset`/`fill_()` 与同步放空队列，C600 多态桥接器用无同步 `perf_counter()` 假测速，Atrex 适配器缺 200ms 预载与只读清缓存且用异步发射耗时拼凑假 `wall_us`，批量事件还会掩盖主机端偷跑开销。战役侧 `GetCampaignUsage` 将并发 `gpu_lock_wait_ms` 标量累加后直接从墙钟扣减导致并发排队“倒扣”真实耗时，且 `report.json` 封存前未扣锁等待、收尾 `confirm` 耗时隐身。

## 目标

1. 在 N260（`xcore1020`）与原生 CUDA/MACA C++ 底座实现成熟 CUDA 精确计时：200ms 预载、零脏行只读归约清 L2、无内层同步批量事件、`warm` 设备自旋队列守卫与真实同步 `wall_us`。
2. 统一 C600（`xcore1500`）、Atrex、FlashInfer、SKB 与 `init` 全部适配器的双轨计时协议，并在 `karsi-core` 与 `internal/funnel` 拦截主机开销恶化导致的虚高 `GAIN`。
3. 在 `internal/proc` 与 `internal/store` 按时间区间并集扣减并发 GPU 锁等待（SchemaVersion 不变），保证净墙钟单调不减且跨进程写读一致。
4. 闭合 `internal/search`（含 `sweep` 实时锁等待与封存 `report.json`）的搜索墙钟、锁等待与收尾 `confirm` 分账，并在 N260 真机实测校准。

## 非目标

- 修改 SQLite `SchemaVersion` 或改写历史实验账本原始记录。
- 在生产负载运行期间强行中断 `llama-nemochonk` 跑长时 30 场消融矩阵。
- 修改外部推理引擎（`llama.cpp`）本身的 HTTP 服务端计时逻辑。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：`internal/proc`、`internal/verify`、`internal/probe`、`internal/store`、`internal/tools`、`internal/scheduler`、`internal/gateway` 职责唯一。
- 保持全部既有 CLI flag、MCP 工具名与 `ColdProtocol`（`pre_call_flushes == samples`）兼容；完成后对子进程参数与文档字符串反扫，并在真实 CLI 进程验证端到端调用。
- `px-ts:/opt/llm/karsi-n260/local-hw/` 保持合规隔离不入库；修改远端 N260 套件前先做完整备份并经 `n260-ctl preflight-exclusive` 校验独占状态。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 采用只读流式归约清 L2 + 批量流事件 + `warm` 设备时钟自旋守卫 | 消除脏行写回争用与多子核发射气泡泄漏，对齐 `nvbench`/`FlashInfer` 标准 | 采样内 `cudaDeviceSynchronize` + `cudaMemset`：混入同步开销与脏写回税 |
| 独立测量同步单次 `wall_us` 并在 `karsi-core` 设主机开销退化门禁 | 防止候选将计算转移至主机预处理借批量 L2 flush 掩盖耗时 | 仅看 `gpu_event_us` 或用 `gpu_us + async_dispatch_us` 拼接：漏检主机偷跑且重叠双计 |
| 用 `scheduler_jobs` 时间戳区间并集计算有效锁等待 | 多 Worker 或 `submit`+`sweep` 并发等同一把锁时精确去重且无需改表结构 | 标量 `SUM(gpu_lock_wait_ms)`：并发等锁 `N` 路会倒扣 `N` 倍墙钟 |
| 封存 `report.json` 前统一计算扣锁预算并单列 `confirm` 耗时 | 消除落盘封存报告与数据库 `GetCampaignUsage` 读回不一致 | 落盘后再覆盖内存 `rep.Budget`：封存 JSON 留存未扣锁脏值 |

## 设计矩阵

| 目标 \ 设计参数 | P1 原生CUDA与N260计时核 | P2 全适配器双轨与防偷跑门禁 | P3 锁等待区间并集记账 | P4 战役分账与N260真机闭环 |
|---|---|---|---|---|
| 1 原生CUDA与N260精确计时 | X | | | |
| 2 全适配器统一与防偷跑门禁 | X | X | | |
| 3 锁等待区间并集存储记账 | | | X | |
| 4 战役分账与N260真机闭环 | X | X | X | X |

## 验收标准

1. 当在 N260 真机（`xcore1020`）以 `cold` 与 `warm` 模式运行 `op1`–`op6` 及原生 `harness.cu` 时，采样窗内零主机同步、零 `cudaMemset` 脏冲刷，输出精确 `samples_us`、`gpu_event_us`、`wall_us` 与 `pre_call_flushes`，且 A/A 配对自检无系统偏移。验证：`ssh px-ts` 独占真机运行 6 算子套件与 A/A 校准脚本。
2. 当运行 C600（`c600_polymorphic_bridge.py`、`c600_prefill_*`）、Atrex、FlashInfer、SKB 与 `init` 适配器，或候选借主机端额外开销伪造 `gpu_event_us` 提速而 `wall_us` 退化时，全适配器执行 200ms 预载与只读清缓存，`karsi-verify` 拦截虚高 `GAIN`。验证：Python/Rust/Go 单元测试与 `karsi-verify selftest`。
3. 当同一战役内多个 Worker 或 `submit`/`sweep`/`profile` 并发等待同一 GPU 锁时，写入 `internal/store` 后经 `GetCampaignUsage` 跨连接读回的 `GPULockWaitMillis` 等于重叠时间区间并集且 `WallMillis` 单调不减、永不倒扣。验证：`go test -race ./internal/proc ./internal/store ./internal/campaign`。
4. 当 `campaign_sweep` 遇锁等待或配额耗尽、及 `campaign_finish` 执行收尾 `confirm` 并封存 `report.json` 时，实时锁等待准确入账，封存 JSON 与数据库读回的搜索净墙钟、锁等待秒数、收尾 `confirm` GPU 秒数完全一致，且真实 CLI 进程在 N260 真机跑通完整闭环。验证：`make check`、真实 CLI 端到端测试与 N260 真机 `screen`/`campaign` 实测。

## 待决定

- 无（按用户指令“全部处理掉，先在 N260 上开发”采用默认值直接执行）。
