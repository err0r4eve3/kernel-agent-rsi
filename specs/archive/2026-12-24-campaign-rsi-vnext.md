# Campaign RSI vNext：评测信号校准、配额归因与分桶合成

状态：已交付　日期：2026-12-24　时间预算：2 个会话（估计 1–2，或 `/goal` 通宵自主迭代至 07:30）

## 问题

Colab NVIDIA L4 封存基准（`karsi-baseline` `d4f57dd`，6 算子 84 shapes ABBA 几何均值 `5.581x`，总墙钟 `11144s`、GPU 占比仅 `25.8%`，详见 `scratch/2026-12-23-colab-l4-baseline/retrospective-l4-vs-aka.md`）暴露出 5 类制约自对标 RSI 进化的系统缺陷：（1）内层计时混入慢 vCPU Python 派发（`~49 us`）且优化 5 个抽样 shape 的算术 `total_time`，诱导 ~40% 提交雕琢 `ck.run` 胶水并在未抽样中间桶（如 `causal_conv1d` shape 2、`silu_and_mul` 非对齐桶）与未覆盖参数（`moe` 分组路由）上退化；（2）`KP21` 误杀合法 `@triton.jit.warmup()`，T0 禁令未在首屏透出导致 6 次秒拒前白烧 `2165s` 思考，且零 GPU 秒拒与同哈希 `score` 挤占 1/3 `max_submissions` 配额；（3）常驻评测被迫设 `monitor="noop"` 致冷态抖动冤杀好候选（`mla s09`）；（4）战役未绑定硬件 `arch` 致 16 条经验全落入 `[unknown-arch]`；（5）单链 2–5 节点爬山缺零 LLM 分桶扫参与 Python 按桶最优核静态路由合成。

## 目标

1. T0 静态规则放行 `@triton.jit` 的 `.warmup(` 预编译引用，且常驻评测经 `internal/probe` 支持排除 worker 自身 PGID 的前后频率/外部进程采样，将超阈值抖动判为 `NOISY` 而非退化。
2. 适配器输出纯核 `gpu_event_us`（对齐官方 `run_eval.py` 作为主晋级信号）、Triton 编译元数据（`n_regs`、`n_spills`、`shared_bytes`）及算子参数拐角正确性检查；战役默认采用 `geomean` 目标，`quick` 回传 4 桶加权 `SOL%`，`score` 评测算子全量 shapes。
3. 战役账本仅对消耗 GPU 的新探索扣减 `max_submissions`（同哈希 `score`/`confirm` 免费，T0 零 GPU 秒拒带上限豁免），`campaign_start` 强制绑定硬件 `arch` 标签（消灭 `unknown-arch` 并迁移已封存 L4 账本）且首屏透出 T0 硬红线。
4. 战役工具面提供零 LLM 分桶编译超参快扫（`campaign_sweep`）与 Python 按桶实测最优 Triton 核静态分派合成，合成产物通过 T0 与全 shape T2 门禁。
5. 在 Colab NVIDIA L4 同模型（`Gemini Neon Medium`）、同探索预算（`max_submissions=12`）下相对封存 `karsi-baseline`（`5.581x`）完成自对标 RSI 回归并量化框架净贡献。

## 非目标

- 补跑或维护外部 `AKA` 编排器基线：后续迭代统一以本仓库封存的 `karsi-baseline`（L4 `5.581x`）作同口径自对标。
- 解冻或扩写 `internal/orchestrate` 自研内层代码代理循环。
- 修改官方 `atrex-bench-v0.1.0/scripts/run_eval.py` 终审脚本或放宽既有精度容差、`KP27–KP28`、`post_bench_replay` 门禁。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：静态规则改在 `crates/karsi-core/src/lint.rs`；GPU 频率与进程采样实现于 `internal/probe`（登记 `probe.Registry`）；子进程组管理复用 `internal/proc`；SQLite 账本与迁移收口在 `internal/store`；外部代理工具定义在 `internal/tools`；GPU 槽位调度经由 `internal/scheduler`；出站 LLM 调用保持在 `internal/gateway`（本规格不新增 HTTP 出站）。
- 封存目录 `scratch/2026-12-23-colab-l4-baseline/{best_kernels,judge}` 保持只读不覆盖；`unknown-arch` 标签修复仅作用于复制后的演进经验库或显式迁移目标。
- 全部改动须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`make test`、`make test-race` 与 `make check`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 搜索晋级主信号改用纯核 `gpu_event_us` + `geomean`（保留 `wall_us` 作辅助诊断），`score` 跑全量 shapes | 直接对齐官方 `run_eval.py` 终审函数，根治 40% 预算空耗于 Python 派发胶水与 5-shape 抽样漏桶 | 继续用含派发的 `total_time`：优化方向与终审偏离且大 shape 掩盖小桶退化 |
| 同源码哈希 `score`/`confirm` 不扣 `max_submissions`，T0 零 GPU 秒拒最多豁免 6 次 | 把 12 次预算全部还给真实 GPU 假设探索，同时防止弱模型无限触发 T0 死循环 | 所有提交一刀切扣配额：锁分与语法微调吃掉 1/3 以上探索预算 |
| `campaign_start` 强制解析 `arch`（缺省从 `probe` 指纹推导，失败显式报错而非写 `unknown-arch`） | 保障 `5cad664` 与 `dcd3b7a` 的按架构隔离检索与 Dream L1 沉淀命中真实硬件 | 允许空 `arch` 静默回退 `unknown-arch`：跨卡经验串台或永久失联 |
| Python 多核分派采用账本内已验证节点的按桶静态路由合成并重过 T0/T2 | 零额外大模型推理成本即可消除大小 shape 顾此失彼与手写 380 行分支漏桶 | 完全靠大模型手写多分支单文件：耗时长且易漏中间 shape 区间 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `lint.rs` `.warmup` 与 `internal/probe` 常驻监控 | P2 纯核 `geomean` 全量 `score` 与编译/SOL 适配器 | P3 账本探索配额、`arch` 硬绑定与首屏红线 | P4 `campaign_sweep` 与 Python 按桶路由合成 | P5 Colab L4 同预算自对标 RSI 回归 |
|---|---|---|---|---|---|
| 1 T0 `.warmup` 与常驻抗噪探针 | X | | | | |
| 2 纯核 `geomean` 与编译/拐角反馈 | X | X | | | |
| 3 配额记账、`arch` 绑定与首屏红线 | X | X | X | | |
| 4 零 LLM 扫参与 Python 按桶合成 | X | X | X | X | |
| 5 Colab L4 自对标 RSI 验收 | X | X | X | X | X |

## 验收标准

1. 当候选源码仅通过 `kernel_fn.warmup(...)` + `ck.run(...)` 启动 `@triton.jit` 核时，`karsi-verify lint` 判定 `passed=true` 且零 `KP21` 报错；当常驻 T2 开启 `nvidia-smi`/`rocm-smi`/`mx-smi` 监控且采样期发生模拟频率漂移或外部计算进程侵入时，系统排除 worker 自身 PGID 并将该轮标为 `NOISY` 而非 `REGRESSION`。验证：`cargo test --workspace` 与 `go test ./internal/probe/... ./internal/adapter/... ./internal/funnel/...`。
2. 当战役执行 `quick` 与 `score` 时，适配器回传 `gpu_event_us`、`n_regs`、`n_spills`、`shared_bytes`、4 桶 `SOL%` 及参数拐角检查结果（拦截 `moe` 分组路由退回慢路径或错误实现），且 `score` 按全量 shapes 的 `gpu_event_us` 几何均值判定晋级。验证：适配器单测与 `go test ./internal/campaign/... ./internal/search/...`。
3. 当战役以 `max_submissions=12` 运行时，对已通过 `quick` 的同一源码哈希执行 `score` 或 `confirm` 以及前 6 次零 GPU T0 秒拒均不增加探索配额计数；`campaign_start` 返回首屏 T0 禁令提示，且产出的 `playbook_bullets` / 经验边全部携带真实架构标签（如 `sm_89`，零条 `unknown-arch`）。验证：`go test ./internal/campaign/... ./internal/tools/... ./internal/search/...` 及封存库迁移校验。
4. 当对含编译旋钮的候选调用 `campaign_sweep` 或对多节点账本调用 Python 按桶合成时，系统在不发起任何 `internal/gateway` LLM 请求的前提下产出合法 `.py` 候选并通过 T0 `lint` 与全 shape 正确性复核。验证：`go test ./internal/tools/... ./internal/search/...` 与真机算子回放。
5. 当在 Colab NVIDIA L4 用 `Gemini Neon (Medium)` 与 `max_submissions=12` 重跑目标算子战役并执行官方 `run_eval.py` ABBA 终审时，几何均值加速比高于 `karsi-baseline` 同算子基线、零 T0 盲猜返工且 GPU 有效时间占比提升。验证：`scratch/2026-12-24-l4-rsi-vnext/` 终审 JSON 与复盘报告。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 修复 `lint.rs` `.warmup` 误拦，补齐 `internal/probe` 排除自身 PGID 的常驻 T2 前后监控 | 1 |
| M2 | 升级适配器纯核 `gpu_event_us`、编译元数据、参数拐角探针、全量 `score` `geomean` 与 4 桶 `SOL%` | 2 |
| M3 | 实现探索配额记账、强制 `arch` 标签绑定（含 L4 经验迁移）与 `campaign_start` 首屏 T0 红线提示 | 3 |
| M4 | 实现 `campaign_sweep` 零 LLM 分桶快扫与 Python 按桶最优核静态分派合成 | 4 |
| M5 | Colab L4 同模型同预算自对标 RSI 实跑与官方 `run_eval.py` ABBA 终审对账 | 5 |

## 待决定

- 已定：P4（零 LLM 扫参 + Python 按桶静态路由合成）留在本规格一并交付，在 M3 / M4 分阶段跑 L4 快筛打点以兼顾单步归因与上限。
- 已定：M5 Colab L4 真机自对标先跑 3 个代表算子（`causal_conv1d`、`silu_and_mul`、`fused_qkv_rope`）过门后再跑齐 6 算子更新封存基准，随后若未到 07:30 继续下一轮“实验→分析→框架 RSI”闭环。
- 已定：无人值守 `/goal` 长跑期间保持 `127.0.0.1:18765` Colab L4 会话在线并定时心跳保活（避免中途掉线需浏览器人工重连），07:30 收官汇总后再决定释放。
