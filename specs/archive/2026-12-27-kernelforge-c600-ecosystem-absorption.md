# KernelForge 机制吸收与 C600 生态纵深（零新参数默认开启）

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

对照 `AMD-AGI/Hyperloom`（KernelForge）源码，当前主路径仍缺条件作用域负例重开、编译产物驻留悬崖自动内联回执、微核方差主导局部补测、C++ 扩展缓存隔离与 Graph-Safe 热路径分配拦截、单组计数器硬错熔断与一行式停顿处方、同基线历史冠军本地重测热启动、并发首轮错峰热缓存、跨 Harness 停滞接力，以及面向 C600 的四层正交知识路由。

## 目标

1. 在 `L0` 支持条件作用域负例（`held_fixed` 结构常量变更自动标 `RE_OPENABLE`）、C600 四维正交知识卡与分层索引，以及零 Token 编码代理 CLI 可用性探针。
2. 在 `L1` 默认启用按候选哈希隔离 `TORCH_EXTENSIONS_DIR`/`TRITON_CACHE_DIR`、非驻留相同机器码短路、ELF/日志驻留悬崖摘要、Graph-Safe 热路径零分配校验、微核方差主导局部补测，以及 `mcProfiler` 硬错熔断与首行停顿比值处方。
3. 在 `L3` 默认启用同基线历史确认冠军的本地重测热启动、`GAIN` 后短窗口正向保持与假设核验、三桶代表 Case 剖析抽样，以及 C600 停滞期原生 C++/指令流水下潜引导。
4. 在 `L4` 与 C600 适配器默认启用多 Worker 首轮错峰共享 Prefix Cache、连续空转跨 `claude/codex` 自动接力，以及多态桥接器私有 `.so` 签名与热路径分配检测。

## 非目标

- 不新增也不删改任何 CLI 子命令、CLI Flag（预算 `<= 320`）或 MCP 工具（预算 `<= 22`）。
- 不修改 `internal/store` 的 SQLite Schema（保持 Schema 15 不变），不改动 Go↔Rust IPC 结构体。
- 不引入算术平均加速比或 `30 dB` SNR 宽松门禁。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：探针归 `internal/probe`，子进程隔离、文件锁与原子写归 `internal/proc`，调度收据归 `internal/scheduler`，架构归一归 `internal/verify`，延迟降幅与倍数换算归 `internal/memory`，工具面归 `internal/tools`，正例唯一晋级归 `internal/store`（`PromoteGain`），LLM 出站网关归 `internal/gateway`。
- 保持 `CGO_ENABLED=0`、`A1–A10` 与 `C1–C18` 全绿；缺失测量值按未知处理而不当成 0 或通过；额外 GPU 评测如实计量；不新增孤儿 `.json`/`.jsonl` 文件名，不吞错。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 全部 11 项能力零新子命令、零新 flag 默认开启 | 防止表面膨胀与弱模型/用户漏配开关 | 新增 CLI flag：违反 2026-12-27 零新参数原则 |
| 负例作用域通过 `episode.Metadata[held_fixed]` 落地 | 零 Schema 变更即可闭环写入与 `ClosedIndex` 读回 | 新增 SQLite 表：破坏 Schema 15 冻结约束 |
| 热启动仅重测同基线哈希+同架构+已关闭 `CONFIRMED` 冠军并经 `o.Submit` | 守住 `A10` 唯一晋级入口与身份边界，避免串台 | 直接注入正例或仅按文件名匹配：会重演 `cec1bd4` 身份污染 |
| `HotPathAllocs *int` 为 `nil` 时不误杀，仅实测 `> 0` 拒绝 | 区分“运行时未采集”与“已测出动态分配” | 缺省当 `0` 或缺省即拒：误伤 CPU/mock 适配器 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 作用域记忆/C600 知识/CLI 探针 | P2 `L1` 适配器/漏斗/剖析默认门禁 | P3 `L3` 战役热启动/保持窗口/下潜路由 | P4 `L4` 并发错峰/跨代理接力/C600 桥接 |
|---|---|---|---|---|
| 1 `L0` 记忆、知识与探针 | X | | | |
| 2 `L1` 适配器、漏斗与剖析 | X | X | | |
| 3 `L3` 热启动、保持与下潜 | X | X | X | |
| 4 `L4` 错峰、接力与桥接 | X | X | X | X |

## 验收标准

1. 当写入含 `held_fixed` 常量的负例后按 `ClosedIndex` 读回时，同常量异父代保持 `CLOSED_REFUTED`、`BLOCK_M=64->128` 变更自动标 `RE_OPENABLE`、缺省 `CurrentSource` 保持 `REFUTED_ON_OTHER_PARENT`；`SelectLayeredEcosystemCards` 在 `xcore1500` 返回四层正交卡片且不串台至 `sm_89`；`CheckAgentCLIReadiness` 零 Token 判定存在/不存在 CLI。验证：`CGO_ENABLED=0 go test ./internal/memory ./internal/kb ./internal/probe`。
2. 当适配器编译/测时运行时，`TORCH_EXTENSIONS_DIR`/`TRITON_CACHE_DIR` 按 `workCache` 自动隔离且不覆盖显式配置，ELF/旁路资源自动回填驻留悬崖，非驻留 `identical_binary` 自动短路 T2，`HotPathAllocs==nil` 放行而 `>0` 拒绝，微核方差占比 `>50%` 且耗时占比 `<25%` 时仅追补该 case 并计入 `FWERComparisons`，`mcProfiler` `"error 38"`/`"SIGABRT"` 立即熔断并输出停顿比值处方。验证：`CGO_ENABLED=0 go test ./internal/adapter ./internal/funnel ./internal/profiler`。
3. 当新战役启动且数据库存在同基线 `CanonicalCodeHash`、同架构、已关闭且正向复核通过的历史冠军时，系统自动经 `o.Submit` 本地重测并以延迟降幅 `%`（经 `internal/memory` 换算）读回成为首个 `best_so_far`，而不同基线或未确认战役绝不触发；新晋冠军在 `Visits<=2` 保持窗口内优先复访且 C600 停滞期输出下潜指引。验证：`CGO_ENABLED=0 go test ./internal/search`。
4. 当多 Worker 并发启动时首轮错峰等待 `worker-1` 首包或超时不死锁，双 CLI 就绪且连续 2 会话未推进最佳增益时自动切换 `claude <-> codex`，C600 多态桥接器固化私有 `.so` 并检出热路径分配，且全量门禁与防泄漏检查通过。验证：`make build && make test && make test-race && make check && python3 -m unittest discover -s examples/maca_adapter -p 'test_*.py'`。

## 待决定

- 已定：全部 11 项无冲突机制与 C600 四维知识纵深均零新参数默认开启。按默认值执行。
