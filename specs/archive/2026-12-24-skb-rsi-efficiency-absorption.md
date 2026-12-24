# SWE-kernel-bench 与 RSI-Efficiency 核心机制吸收

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 1.5–2 小时）

## 问题

对照 `IBM/swe-kernel-bench(-harness)`（arXiv:2612.21630）与 `junle-li/RSI-Efficiency`（arXiv:2612.22689），当前底座存在 4 处缺口：（1）评测适配器未拦截返回参考张量切片别名、非法输出 stride 布局与靠降低返回精度放宽 `atol/rtol` 的作弊路径，且未区分输入/参考/候选三侧 OOM；（2）`internal/harness` 的 `RunHarnessRSI` 仅按二值通过数在单一集合筛选，缺少全轨迹 token 成本上限、共同成功任务净省本校验（防提前失败躺平假省本）、回本任务数上限与 `n → n+m → Selection` 三段防选择偏差评测；（3）`internal/bench` 尚不能离线导入 `SWE-kernel-bench` 160 题（含 15 道 DeepSeek MLA/NSA/V4 真题）生成带 Gold 对标的战役包；（4）上述机制尚未在真机 GPU 上端到端核验。

## 目标

1. `internal/adapter`、`internal/funnel` 与 Python 适配器落实 `untyped_storage` 地址区间重叠拦截、`output_layouts` stride 前置校验、参考 `dtype` 单向锁死容差、warmup/计时种子隔离，以及 `inputs_oom / reference_oom / candidate_oom` 归因与异常帧显存立清。
2. `internal/harness` 与 `cmd/karsi-rsi` 落实全轨迹 token/回合成本门禁、共同成功任务净省本校验、`BreakEvenTasks` 摊销阈值及 `Screen(n) → Expand(n+m) → FrozenSelection` 三段评测。
3. `internal/bench` 与 `cmd/kernel-agent-rsi` 提供 `bench swe-kernel-import`，按架构与语言对筛选离线 `SWE-kernel-bench` 题库并导出带防作弊适配器与 Gold 对标的战役目录。
4. 在 `winHome` RX 7900 XTX（`gfx1100`）真机上跑通导入的 `sgl-project_sglang/24728/e0`（DeepSeek-V4 融合 `hash_topk`）Source/Gold 对标评测与三类作弊核拦截。

## 非目标

- 引入 `SWE-kernel-bench` 的 Python `pydantic` 控制面依赖或在线 GitHub PR 爬取管线。
- 向系统提示词注入 Caveman 式全局简短回复指令（arXiv:2612.22689 已证其令多轮任务总 token 翻倍）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖与六大规范面：子进程隔离走 `internal/proc`，SQLite 持久化走 `internal/store`，探针走 `internal/probe`，工具注册走 `internal/tools`，唯一出站 LLM HTTP 走 `internal/gateway`，资源准入走 `internal/scheduler`；保持 `CGO_ENABLED=0` 与零 Python 控制面。
- 保持 `cmd/kernel-agent-rsi` `usage()` 契约一致，全部改动通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race`、`make check`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 在 `eval_rules.py` 与 `internal/adapter`、`internal/funnel` 双端固化存储别名、stride、单向容差与三侧 OOM 归因 | 堵住 view 切片别名与降精度钻空子，同时将 `inputs_oom` 归为 `ErrInfra` 避免误罚候选核 | 仅查 `data_ptr()` 相等或统一当编译错误：漏检偏移 view 且把形状超限算成候选缺陷 |
| `RunHarnessRSI` 同时考核总成本不超基线、共同达标任务净省本及 `BreakEvenTasks` 上限，并支持 `n → n+m → Selection` 三段切分 | 消除 AppWorld 式“靠共同失败早退刷低均值”假省本、RRSI 万级任务难回本及单集选择偏差 | 仅在单一验证集看平均分或只加简短提示词：易过拟合且忽略搜索摊销成本 |
| 纯 Go 实现 `bench swe-kernel-import` 解析 `manifest.json` 与受限 `metadata.yaml` 并生成独立战役包 | 保持零 Python 控制面，直接复用 119 道非 Hopper 真题与 Gold 性能标尺 | 调用上游 Python `swe_kernel_bench_harness` CLI：引入跨语言控制面耦合且绑定 CUDA-only `ensure_cuda` |
| 在独立 `git worktree` 开发并在 `winHome` RX 7900 XTX 验证 `sglang/24728` | 与主工作区并行任务物理隔离，且 `sglang/24728` 原 PR 正是面向 AMD ROCm 的 DeepSeek-V4 融合核 | 仅跑本地合成单元测试：违反真边界验证原则 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `adapter`/`funnel` 防作弊与 OOM 归因 | P2 `internal/harness` 成本回本与三段门禁 | P3 `internal/bench` `swe-kernel-import` | P4 `winHome` `gfx1100` 真机对标验收 |
|---|---|---|---|---|
| 1 适配器防作弊与三侧 OOM 归因 | X | | | |
| 2 Harness RSI 成本回本与三段门禁 | X | X | | |
| 3 `SWE-kernel-bench` 离线导入器 | X | | X | |
| 4 `winHome` 真机对标与防作弊实测 | X | X | X | X |

## 验收标准

1. 当候选核返回输入/参考底层 `untyped_storage` 区间重叠视图、违反声明的 `contiguous`/`column_major` stride、或将 fp32 输出降为 bf16 试图放宽容差时，系统判定 `correct=false` 并输出对应诊断；当发生 `inputs_oom` 时归为 `ErrInfra`，发生 `candidate_oom` 时拒收候选。验证：`pytest examples/flashinfer_trace_adapter/test_eval_rules.py examples/atrex_triton_adapter/test_karsi_official_adapter.py` 与 `go test ./internal/adapter/... ./internal/funnel/...`。
2. 当候选 Harness 总 token 超上限、仅在失败任务早退导致共同达标任务未省本、搜索回本任务数超 `MaxBreakEvenTasks`、或在 `Screen(n)` / `FrozenSelection` 未达质量下限时，`RunHarnessRSI` 拒绝晋升并在收据记录原因与 `BreakEvenTasks`。验证：`go test -race ./internal/harness/... ./cmd/karsi-rsi/...`。
3. 当运行 `kernel-agent-rsi bench swe-kernel-import` 指向本地 `SWE-kernel-bench` 条目目录并指定 `--arch` / `--target-type` 时，系统输出筛选摘要并在 `--out-dir` 生成含 `source.py`、`gold.py`、`infra.py`、防作弊评测驱动与 `adapter-spec.json` 的可运行战役包。验证：`go test ./internal/bench/... ./cmd/kernel-agent-rsi/...`。
4. 当在 `winHome` RX 7900 XTX 上对导出的 `sgl-project_sglang/24728/e0` 战役包运行 `source.py`、`gold.py` 及三类作弊核评测时，Gold 通过全部 workload 正确性并测得相对 Source 真实加速比，三类作弊核 100% 被拒。验证：`winHome` 真机实测 JSON 输出与全仓 `make test`、`make test-race`、`make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `eval_rules.py`、两套适配器与 `internal/adapter`、`internal/funnel` 防作弊三补丁及三侧 OOM 归因 | 1 |
| M2 | `internal/harness` 成本-质量双门禁、共同成功净省本、`BreakEvenTasks` 与三段防过拟合评测 | 2 |
| M3 | `internal/bench` `ImportSWEKernelBench` 与 `bench swe-kernel-import` 战役包导出 | 3 |
| M4 | `winHome` RX 7900 XTX 真机实测 `sglang/24728` DeepSeek-V4 题目、独立对照审查与全门禁归档推送 | 4 |

## 待决定

- 真机验收默认采用在线的 `winHome` RX 7900 XTX（`gfx1100`）实测 `sgl-project_sglang/24728/e0` DeepSeek-V4 融合 `hash_topk` 题（按默认值执行）。
