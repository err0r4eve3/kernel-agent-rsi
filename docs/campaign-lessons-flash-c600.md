# 揭榜挂帅全量经验总结与 DeepSeek Flash（C600）优化总纲

本文汇总过往 C500 算子竞赛（Fused MoE 与 NSA 稀疏注意力）的核心经验教训，并映射到 **C600 / MACA 上 DeepSeek Flash（FlashMLA / DSA 稀疏注意力）性能优化**。所有硬件上限示例均已脱敏；真实芯片参数一律通过 `--arch-spec` 外部注入，禁止硬编码进公开仓库。

---

## 1. 现状对照：已固化 vs 本次融入 vs 待代码化门禁

| 状态 | 类别 | 具体内容 |
| --- | --- | --- |
| **已固化在代码**（v0.1–v0.9 + `karsi-relay`） | 隔离评测与判决 | 独立进程 ABBA/BAAB 配对、7 态判决引擎、FWER Bonferroni 缩放、A/A 漂移检查、物理字节下限 `SUSPICIOUS_TOO_FAST` |
| **已固化在代码** | 防静默空操作与签名 | 缺失原生签名强制 `CHECK_MEASUREMENT`、冷态无真实冲刷证据禁自填 `pre_call_flushes`、物理卡占用前后采样 |
| **已固化在代码** | Profiler 与诊断 | `ncu`/`nsys`/`mcprofiler`/`rocprofv3` 统一 `karsi-profile/v1`、三限驻留与单波判据、`mcprofiler` 固定窗口警示、7 类数值错误归因、`diag resource-diff` |
| **已固化在代码** | 64-lane 与 FlashMLA | `KP11–KP14` warp64/barrier/expf lint、FP8 NoPE + BF16 RoPE + Split-KV Roofline、C11/C++17 `dispatch_router.h` |
| **已固化在代码** | 慢模型闭环与护栏 | APC 前缀缓存、SSE 保活、修复轮关闭思考、IDW 代理调参、零 LLM 正交交叉、`karsi-relay` 外网顾问中继与编辑护栏 |
| **已固化在代码** | 记忆与查重 | 三层溯源记忆（L2/L1/L0）、`memory closed-index`（`INCONCLUSIVE` 不关机制）、`memory mixed-effects`、`screen --compile-only` |
| **本次融入**（KB / Playbook / Skill / 模板） | 硬件机理与诊断 | 四段物理天花板拆解、LDS 驻留红线、R=2 同缓冲复算、Direct Fragment Load、Branchless Clamp + Mask、Grid 快轴对齐 L2、Cold-Call 页循环、MIR canonical no-op 门禁 |
| **本次融入** | 实验与运维纪律 | Day-0 3 锚点代理校准、单源码扫描器 + 先消融算上界、叠加版对固定基线直测、`cand_err/ctrl_err` 误差倍率、禁双假设打包、`<2%` 直接 ≥8 对、快慢双峰分层、断线重连与口令同步 |
| **待代码化**（等并行代理合入后实施） | 3 项硬门禁 | ① `oracle.rs` 增加 `cand_err / ctrl_err` 误差倍率告警/门禁；② CLI 增加 `calibrate-proxy`（3 组已知真值差校准本地代理）；③ `orchestrator` 在叠加合入后自动触发对固定基线的双向直测，并对预期收益 `<2%` 自动升至 `>=8` 对 |

---

## 2. 硬件与编译器底层机理（C500 经验 → C600 DeepSeek Flash 迁移表）

以下每条机制迁移到 C600 前，都须先在真实 C600 `--arch-spec` 与目标输入分布下做单项对照，因为不同代际架构的寄存器文件、LDS 容量和编译器后端行为可能改变收益方向。

| 机制与历史教训 | C500 典型现象（脱敏） | 在 DeepSeek Flash（FlashMLA / DSA）上的落点 |
| --- | --- | --- |
| **四段物理天花板拆解** | 曾把单个手写 copy kernel 误当 DRAM 上限；拆解后确认瓶颈在 Global→LDS tile 请求退休速率，远低于纯 MMA 与框架原生 DRAM copy | Day-0 先测框架原生 DRAM copy、纯 MMA（tile 驻留一次）、完整算子与单 CTA 空核启动底噪，再据此决定攻计算、访存字节还是 tile 请求次数 |
| **LDS 驻留红线** | 64 KiB/CU 预算下，单 CTA 占满 64 KiB 将驻留从 2 CTA 砍到 1 CTA，降速约 20%+；降到 ≤32 KiB 恢复双 CTA 驻留是最大单步收益 | 检查 FlashMLA Prefill/Decode 的 shared/LDS 占用；融合作业变慢时，优先排查是否多开了一份额外缓冲打残驻留，而非否定融合本身 |
| **R-way 同缓冲复算输出** | 单块 tile 几何触顶后，1 CTA 串行复用同一块 B 缓冲算 `R=2` 个共享 A 的输出块，不增 LDS、每输出块 tile 字节降 25%；`R=4` 触发 256 reg/thread 溢出雪崩 | MLA Decode/Prefill 中多 query head 组或相邻 token 共享 KV latent 时，试 `R=2` 复用 KV 缓冲并紧盯 `diag resource-diff` 的寄存器/spill |
| **Direct Register-Fragment Load** | 对满足 128-bit 合并访存与 MMA 片段布局的操作数跳过 Shared/LDS 中转，直入寄存器片段，省去往返与同步 | 对 GQA/MLA 中同组多头共享 KV 时的 `Q` 或 `V` 评估直接片段加载；仅把必须跨线程共享的 `K`/统计量留在 Shared/LDS |
| **Branchless Clamp + Score Mask** | `if (valid) load()` 在后端易触发守卫加载串行化与加载下沉，在每条加载前插入额外等待屏障，破坏软件流水 | 针对 DSA top-K `-1` sentinel 与非对齐尾部，先将索引钳制到安全有效地址做无条件 128-bit 加载，再在打分阶段用 `-inf` mask 维持语义；必跑越界/不规则/`NaN` 毒化验证 |
| **Grid 快轴对齐 L2 复用** | 下游矩阵乘快轴放反导致并发 CTA 零 L2 复用；换轴仅 2 行改动带来显著提速 | 把共享同一 KV page 或同一 `Q` 块/latent 块的维度映射到 `blockIdx.x`（快轴），让并发 CTA 经 L2 共享 |
| **Cold-Call 页循环与预取** | 首调计入耗时时，提前发射不依赖索引的读取并按 ~1 MiB 区域轮转 CTA 序可摊平首访延迟；暖态下该收益常消失甚至反号 | 区分服务场景是冷态还是暖态：不依赖稀疏索引的 `Q`/scale 预读提前发射，但只在目标协议下裁决胜负 |
| **最终 MIR canonical no-op 证伪** | 部分源码调度或编译选项经后端规范化后指令序列逐字节相同；仅减 MMA 或消 8 B stack 未必提速全路径 | 源码/标志改动先看最终 MIR/反汇编与 `.text` 签名：逐字节相同直接停，不上 GPU；胜负只认端到端耗时 |
| **形状分派与索引分布失配** | 通用核难兼顾短序列固定开销与长序列带宽；但相邻 token 复用遇到随机索引时失配成本可达 1.1–1.75x | 按 `regime` 拆分路由（`decode_memory` / `prefill_compute` / `launch_bound`），用 `bench router-fit` 生成 `dispatch_router.h`，连续与随机索引均须独立验收 |

---

## 3. 评测、代理校准与实验叠加纪律

1. **Day-0 三锚点校准本地代理**：启用冷冲刷、暖循环或侧流压力代理前，先用至少 3 组已知目标环境真值差验排序方向；如果代理排反顺序或明显失真，就直接弃用。
2. **Day-0 单源码扫描器 + 先消融算上界**：先建低成本单源码参数扫描（比配对快约一个数量级），把 tile/warps/stages/split-KV 旋钮扫完；准备写复杂新结构核之前，先做阶段消融算上界，如果上界低于目标线就直接放弃。
3. **单步定方向，叠加版对固定基线直测**：由于跨运行漂移有时大于单步收益（历史上 6 步相加曾高估真实收益约 5 倍），所以单步 A/B 只用来定方向。组合时每次合入一个局部改动并剔除完整算子上不能复现的组件，最后再拿叠加版对固定原基线做双向配对与 A/A。
4. **误差倍率门禁（`cand_err / ctrl_err`）**：只看 `max_abs < atol` 会漏放“少读一半输入但仍在容差内”的坏核（实测误差曾达对照 27 倍），因此每次通过都须同时核对误差倍率与物理字节下限。
5. **严格单变量，禁双假设打包**：若把高精度中间计算和冗余计算删除打在同一步，一旦失败或回退，就会让后续多轮误诊根因，所以每次改动只验证一个变量。
6. **样本量与双峰分层**：预期收益 `< 2%` 的微调直接跑 `>= 8` 对，避免先跑 4 对得到 `INCONCLUSIVE` 再补跑。遇到快慢双峰或时段漂移时，只比同时段交替样本，并单独查看快档分层。
7. **对齐终验指标与得分映射**：如果目标存在取整台阶或端到端 serving 延迟门槛，就用真实回执映射表挑出处于收益边缘的目标，避免盲攻低回报 shape。

---

## 4. 长跑运维与多代理防踩踏

- **禁止单靠 GPU 利用率为 0 判空闲**：编译与链接阶段 GPU=0% 但 CPU/内存满载，极易引发 OOM 互杀。统一使用 `flock` + 宿主内存与运行态进程守卫。
- **远端作业断线重连防互杀**：跟踪器断线不得直接释放队列，必须重连至结果收齐后才放行下一作业。
- **轮换槽位原地替换、不动行序**：避免因改列表顺序导致特定候选长期饿死零回执。
- **精简表同步查重入口**：压缩 `CANDIDATES.md` 或迁移已关条目时，必须同步更新查重脚本/索引检索范围。
- **改口径同步所有自动化**：父本、合规范围或测量协议变更时，同步检查定时任务、脚本默认值与中继队列提示。
- **长跑巡检三要素 + 无变化静默**：每轮检查 GPU 是否在跑、实验机是否可登录、配额/算力余额；无新回执或状态变化时静默，避免空转耗 token。
- **多代理隔离**：单 GPU、单源码树、单台账只允许一个 writer；并行会话先约定目录与编号区间。

---

## 5. 外部优质算子优化 Skill 与工具链评估矩阵（2025–2026）

遵循“自有体系优先、先蒸馏核心再按需引入”的原则，避免把大体积外部 skill 整包塞进全局上下文。

### A. C600 / MACA 与 DeepSeek Flash 直接主力工具链（推荐直接使用或作为对照基线）

| 项目 | 定位与核心价值 | 推荐用法 |
| --- | --- | --- |
| `tile-ai/tilelang-metax` & `MetaX-MACA/TileKernels-Metax` | Python 级 tile DSL，显式管理 Shared/Fragment/异步流水；社区案例显示约 70–80 行 MLA 可逼近手写汇编 | 作为主要内核表达载体与快速原型工具，对照其流水与 layout 写法 |
| `MetaX-MACA/McFlashInfer` & `MetaX-MACA/FlashMLA` | MACA 生态针对 FlashAttention / FlashMLA / PagedAttention 的官方适配实现 | 作为 C600 上的强基线与 KV cache / RoPE / page-table 布局参考 |
| `deepseek-ai/FlashMLA` & `deepseek-ai/DeepGEMM` | DeepSeek 官方 MLA 与细粒度 FP8 缩放 GEMM 参考实现 | 对照 FP8 NoPE + BF16 RoPE 缩放字节、Split-KV LSE 合并与数学语义 |
| `flagos-ai/FlagGems` | 基于 Triton 的多后端算子库（覆盖国产异构卡适配） | 非核心周边融合算子（norm/activation/indexing）的快速对照基线 |

### B. 优质 Agent Skill 与 Harness（建议蒸馏精华进 `kernel-agent-rsi`）

| 项目 | 亮点 | 可蒸馏进本项目的部分 |
| --- | --- | --- |
| `NVIDIA/TensorRT-LLM`（`.claude/skills/`） | `perf-nsight-compute-analysis` 与 `perf-optimization` 协调 playbook | 将其 SOL% / stall 诊断决策树映射到 `mcprofiler` + `kb/`，不整包安装 |
| `Dogacel/auto-gpu-kernel` | MLSys 2026 FlashInfer DSA 赛题 Agent-only 冠军（`kopt` / `kbench` 彻底解耦） | 对照审计 harness/candidate 隔离边界与 DSA 稀疏注意力搜索策略 |
| `AMD-AGI/GEAK`（尤其 v3） | 在 CDNA 64-lane wavefront 架构上闭环优化 DeepSeek MLA，支持 HIP/Triton/FlyDSL | 同属 64-lane 体系，借鉴其多语言后端迁移与 `rocprof` 自动归因思路 |
| `meta-pytorch/KernelAgent` & Meta `KernelEvolve` | 硬件计数器驱动的树搜索 + 持久知识库状态机 | 借鉴其按硬件瓶颈分派子策略和跨算子知识库检索结构 |
| `ZJtoast/kernel-profiler-skill` | 跨 Claude/Codex/Gemini CLI 的便携单算子 profiling playbook | 按需蒸馏源码行级性能回归排查清单 |

### C. 评测基准与辅助剖析工具

| 项目 | 定位 | 适用时机 |
| --- | --- | --- |
| `FASTKERNELS`（2026） | 贴近 vLLM/SGLang 真实推理路径的 384 任务基准 | 提醒把单核收益回归到真实推理引擎端到端吞吐，而非只看微基准 |
| `triton-lang/triton` Proton | Triton 内核级细粒度 profiling 工具 | 上层算子走 Triton 路径时，用于补充算子内阶段耗时剖析 |

---

## 关联文档

- [评测器加固与 7 次真实收紧事件](evaluator-hardening.md)
- [FlashMLA / DSA 慢模型 Playbook](../examples/flash_mla_playbook/README.md)
- [外网顾问中继与弱模型护栏](relay.md)
