# Mistral-5 五路轨迹检出问题的框架级 RSI 收敛

状态：已交付　日期：2026-12-30　时间预算：1 个会话

## 问题

N260 Mistral-5 五路 Neon 战役（58 次提交）暴露五类框架缺口：(1) MACA 下子代理误用 `nvcuda::wmma` / `__dp4a` 触发 16 次慢 `T1_MICRO` 失败，`KP09` 误拦空编译内存栅栏，且缺掩码 KV 空洞 `0.0*NaN` 探针与 `f32->f16` 进位守卫；(2) 单卡并发时编译持锁、`SharedArtifact` 重复预检与同哈希 `T1_MICRO` 重跑拖慢评测；(3) 摩擦与轨迹审计未剥离跨进程 GPU 锁等待且把 `confirm` 关闭间隔误判为代理停顿，数据集入库拒收顶层 JSON 数组；(4) 收尾未晋升超越旧冠军的 `quick` 赢家、紧预算未直切 `score`，且原生多轴 C/CUDA 分桶合成仅看首参导致 `+5.94%` 漏合；(5) `bench amdahl` 缺跨版本单轮归一差分。

## 目标

1. 在 L0 补齐 MACA T0 门禁 `KP40`、空编译内存栅栏放行、`xcore` Matrix Core 知识卡及掩码 KV `NaN` 空洞与 `f32->f16` 进位探针。
2. 在 L1 评测漏斗实现锁外 CPU 预编译、`SharedArtifact` 单二进制预检去重与同哈希 `T1_MICRO` 结果缓存。
3. 在 L1 轨迹审计与数据集入库中剥离 GPU 锁等待、豁免 `confirm` 关闭间隔，并原生解析顶层 JSON 数组报告。
4. 在 L3 搜索引擎支持超越现冠军的收尾 `quick` 自动晋升、尾盘紧预算直切 `score`、多整数轴原生 C/CUDA 分桶路由合成与 MACA 首屏红线。
5. 在 L3/L4 扩展 `bench amdahl` 跨轨迹按轮次归一差分与退化算子检测，并在历史轨迹夹具与全套门禁上完成闭环验证。

## 非目标

- 修改 `internal/store` 的 SQLite 表结构（`SchemaVersion` 不变）或改动 `internal/gateway` 的出站 LLM 协议。
- 重构 `internal/scheduler` 与 `internal/probe` 的底层设备探针接口，或直接向外部上游 `llama.cpp` / `MetaX` 仓库发起 PR。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：架构识别归 `internal/verify`，倍数换算归 `internal/memory`，子进程与原子写归 `internal/proc`，存储归 `internal/store`，探针归 `internal/probe`，工具面归 `internal/tools`，排他锁与调度归 `internal/scheduler`。
- 保持非豁免手工 `score` 在耗尽 `MaxGPUMillis` 时截断为 `void` 的既有契约，`confirm` 新鲜种子复测禁用 `T1_MICRO` 缓存。
- 不删改既有 CLI flag 或 MCP 工具名；新增 `bench amdahl` 可选 flag 须同步 `usage`/文档/技能字符串反扫并通过真实 CLI 子进程端到端调用验证。
- 全量通过 `make test`、`make test-race`、`make check`（`A1–A10`、`C1–C20` 及 `--selftest`、`karsi-verify leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 新增 `KP40` 仅限 MACA C++ 拦截 `nvcuda::wmma` 与 `__dp4a`，放行空 `asm volatile("" ::: "memory")` | 毫秒级阻断 16 次必败提交并保留零停顿寄存器双缓冲编译栅栏 | 按 `warpSize==64` 全局拦截：会误伤 ROCm HIP Wave64 代码 |
| `RunScreen` 在 `lintT0` 后、`lockDevice` 前执行 CPU `Precompile` 并缓存同哈希 `T1_MICRO` | 5 路并发编译不再占用单卡排他锁，编译失败零锁等待即停 | 放宽设备排他锁：会导致多进程计时互相串扰 |
| 摩擦与审计统一扣除 `GPULockWaitMillis`，`AgentStallAlert` 排除 `confirm` 与引擎收尾提交 | 区分单卡多代理锁排队与真实慢评测/代理卡死（`K-AG-04`） | 调高 15s/停顿阈值：会掩盖独占卡上的真实慢失败 |
| 收尾晋升对比 `bestScoredSpeedup*1.01`，原生分桶合成遍历全部整数轴与特征匹配 | 救回后期更高 `quick` 赢家并解开多维参数算子（如 `q8_0_mmvq` `ncols_dst`）合成 | 按测试 case 序号硬编码路由表：违背单调物理分桶契约 |
| `bench amdahl` 新增可选 `--baseline-file` / `--passes` / `--baseline-passes` 做单轮归一对比 | 一条命令检出跨轮次轨迹的真实加速与局部算子退化 | 强制改写原始 trace JSON：破坏只读原始采样证据 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0门禁与探针 | P2 L1锁外预编与缓存 | P3 L1审计剥离与数组入库 | P4 L3晋升与多轴原生合成 | P5 L3/L4 Amdahl差分与验收 |
|---|---|---|---|---|---|
| 1 L0 MACA门禁与NaN探针 | X | | | | |
| 2 L1 锁外预编与去重缓存 | X | X | | | |
| 3 L1 锁等待剥离与数组归集 | X | | X | | |
| 4 L3 尾盘晋升与多轴合成 | X | X | | X | |
| 5 L3/L4 归一差分与全量门禁 | X | X | X | X | X |

## 验收标准

1. 当 MACA C++ 候选含 `<mma.h>`/`nvcuda::wmma`/`__dp4a` 时，T0 报 `KP40` 错误并提示 `__builtin_mxc_mma_*`；空编译栅栏 `asm volatile("" ::: "memory")` 通过 `KP09`；新增 `xcore` 知识卡过 lint，且掩码 KV 填 `NaN` 时未清洗注意力核在探针失败、清洗核通过。验证：`cargo test --manifest-path Cargo.toml && pytest examples/flashinfer_trace_adapter/test_eval_rules.py`。
2. 当适配器支持 `Precompile` 或 `SharedArtifact` 且同哈希 `quick` 晋升 `score` 时，编译在获取 GPU 锁前完成（编译失败 0 次持锁）、单二进制预检仅跑首 case，`T1_MICRO` 命中缓存跳过重跑而 `confirm` 仍强制实跑。验证：`go test ./internal/funnel ./internal/adapter -run 'TestPrecompileBeforeLock|TestSharedArtifact|TestMicroCache'`。
3. 当提交含跨进程 `GPULockWaitMillis`、战役含引擎 `confirm` 关闭提交、或数据集目录含 `abba_*.json` 顶层 JSON 数组时，`slow-failure` 与 `MaxScoreWallSec` 按净耗时计算、不误报 `agent-stall-gap`，且入库写读导出一致、`VerifyCorpusIntegrity` 的 `unparsed_errors` 为 0。验证：`go test ./internal/datarsi ./internal/search -run 'TestLockWait|TestTopLevelJSONArray'`。
4. 当战役已有旧 `score` 冠军但尾盘出现更高全形状 `quick` 赢家、紧预算提交 `auto_promote` `quick`、或多整数参数 C/CUDA 算子（如 `launch_q8_0_mmvq_xcore`）存在互补专长核时，系统自动晋升更高 `quick`、紧预算直切 `score`、按有效整数轴合成单调分桶路由并在 MACA 首屏展示 `KP40` 红线。验证：`go test ./internal/search -run 'TestPreFinishQuickBeatsExistingChampion|TestTailDirectScore|TestSynthesizeNativeMultiAxis|TestMACARedlines'`。
5. 当真实 CLI 子进程执行 `bench amdahl --file <cand> --baseline-file <base> --passes 4 --baseline-passes 2` 时，输出按单轮归一的总加速比与退化算子列表；全仓通过子进程参数与文档字符串反扫及全套门禁。验证：`make test && make test-race && make check && python3 -I ~/.agents/skills/lens/scripts/wiring_audit.py --repo .`。

## 待决定

- 无（按 `autonomous-delivery.md` 全程自主执行并提交推送）。
