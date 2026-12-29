# 参考文献与上游溯源总账

本文件是 `kernel-agent-rsi` 唯一由 Git 跟踪的参考文献与上游框架溯源总账，配套机读 BibTeX 位于 [references.bib](references.bib)。知识卡的开源协议与跨架构清洗记录见 [kb/curated/NOTICE.md](../kb/curated/NOTICE.md)。

> 注：早期多轮调研草稿放在被 `.git/info/exclude` 忽略的 `scratch/` 中；自 2026-12-27 起，所有进入代码、知识库或报告的外部参考均在此登记并在代码改动说明或卡片 `provenance.source_ref` 中显式引用。

---

## 一、Agent 搜索与多智能体编排

| BibKey | 框架 / 论文（标识 · 许可） | 核心思想 | 本仓落地模块 / 代码路径 | 状态 |
| --- | --- | --- | --- | --- |
| `bytedance2026cudaagent` | **CUDA Agent**（Dai et al., `arXiv:2602.24286`, `BytedTsinghua-SIA/CUDA-Agent`） | `CUDA-Agent-Ops-6K` + `SKILL.md` 沙箱 + 里程碑门控长程 Agentic RL | `internal/memory/export_rlvr.go`（`RewardSchedule: "milestone"` + `StepDiscount`）、`cmd/kernel-agent-rsi/cmd_memory.go` | 2026-12-27 新吸收 |
| `dong2025stark` | **STARK**（`arXiv:2510.16996`, Meta & Duke） | Plan-Code-Reflect 角色分工、Grounded Instruction 源码行跨度锚定与记忆树搜索 | `internal/codeslice/anchor.go`（`GroundHotspots`）、`internal/search/campaign_service.go`（`CampaignNextView.GroundedSpans`）、`cmd/kernel-agent-rsi/cmd_campaign_run.go` | 2026-12-27 新吸收 |
| `meta2026kernelfalcon` | **KernelAgent / KernelFalcon**（`meta-pytorch/KernelAgent`） | 分层深层 Agent + 确定性控制面 Early-Win 并行探索与语义保持 | `internal/search/early_win.go`（`CheckEarlyWin`）、`cmd/kernel-agent-rsi/cmd_campaign_run.go`（`--early-win-roofline-pct`） | 2026-12-27 新吸收 |
| `jaber2026autokernel` | **AutoKernel**（`arXiv:2603.21331`, `RightNow-AI/autokernel`） | 整模型 Amdahl 瓶颈排序拆单 + 5 阶段正确性校验环 | `internal/profiler/timeline.go`（`ExtractAmdahlOpsFromTimeline`）、`internal/bench/bench.go`（`AllocateAmdahlBudget`）、`internal/mcp/handlers_diag.go`、`cmd/kernel-agent-rsi/cmd_bench.go` | 2026-12-27 新吸收 |
| `yang2026atrex` | **Atrex-Bench / AKA**（`arXiv:2607.14541`, `macrogrants/alibaba-atrex-kernel-agent` Apache-2.0） | 双层 `gpu-wiki`、trace 驱动全 shape 评测与 Optimization Dropout | `kb/curated/`、`internal/search/dropout.go`、`docs/campaign-lessons-flash-c600.md` | 已吸收 |
| `amd2026kernelforge` | **AMD KernelForge / Hyperloom**（Liu et al., ROCm Blogs 2026-12-21, `AMD-AGI/Hyperloom` MIT） | 四层评测面防篡改、四层有界磁盘上下文与条件作用域负例（`IN_SCOPE/RE-OPENABLE`）、跨并发 Lane 共享 Prefix Cache、跨 Harness Agent Relay 与源码→编译器 ISA 汇编两段式降级精调 | `internal/memory/{scope_constants,coverage}.go`、`internal/kb/kb.go`、`kb/curated/maca-c600-{xcore1500-subsystem-cliffs,tilelang-and-cpp-lowering,mcflashinfer-and-pr-levers}.json`、`internal/probe/agent_cli.go`、`internal/adapter/{elf_resources,gpu_exec,gpu_exec_util,gpu_exec_single,gpu_exec_multi,gpu_exec_multi_check}.go`、`internal/funnel/{occupancy_cliff,episode,stage_t1,stage_t1_case,stage_verdict}.go`、`internal/profiler/cascade.go`、`internal/search/{warm_start,archive,portfolio,optimize_setup,campaign_engine,campaign_service,candidate_helpers}.go`、`cmd/kernel-agent-rsi/cmd_campaign_run.go`、`examples/{_shared/karsi_native_cpp.py,maca_adapter/c600_polymorphic_bridge.py}` | 2026-12-27 新吸收 |
| `amd2026hyperloommultibranch` | **AMD Hyperloom Multi-Branch**（Zheng et al., ROCm Blogs 2026-12-21, `AMD-AGI/Hyperloom` MIT） | 多分支并行搜索 + 单一决策级优先级评测队列（确认/复测优先、单分支在途探索限流）+ 冻结签名裁判 + 集成支跨死分支复测合入 + `--autonomous-agent` 外接自治引擎契约 | `internal/store/submission_store.go`（`queuedSubmissionPriorityOrder`、`ListQueuedByPriority`）、`internal/campaign/ledger.go`（`Pump` 优先级对齐）、`internal/search/{multistart,campaign_lifecycle,campaign_sweep,campaign_next,campaign_solpi,campaign_submit}.go`（非父优胜镜像、跨 `MultiStart` 同身份未篡改 `score` 遗产合成、`in_flight`/`[TeamIntent]` 与单 Worker 探索上限 2） | 2026-12-29 新吸收 |
| `amd2026hyperloomenablement` | **AMD Hyperloom Enablement**（Gong et al., ROCm Blogs 2026-12-21, `AMD-AGI/Hyperloom` MIT） | 确定性 Coordinator 驱动的新模型六步恢复阶梯（只读诊断→参数→补丁→异版安装→PR 定位→编译重建）与复现脚本归档 | 未在单算子内核底座实现整模型 Bring-up（仅对照其确定性调度与准确性门控边界） | 已对照 |
| `wang2025geak` | **AMD GEAK**（`arXiv:2507.23194`, `AMD-AGI/GEAK` Apache-2.0） | 确定性控制面 + 多语言后端（HIP/Triton/TileLang）与 `rocprof` 闭环 | `internal/profiler/rocprof.go`、`kb/curated/gfx1100-triton-rocm-config-knobs.json` | 已吸收 |
| `liao2025kernelevolve` | **Meta KernelEvolve**（`arXiv:2512.23236`） | 硬件计数器驱动图/树搜索与异构加速器持久知识库 | `internal/search/archive.go`、`internal/kb/` | 已吸收 |
| `novikov2025alphaevolve` | **Google AlphaEvolve**（`arXiv:2506.13131`） | 进化式程序归档 + 自动化评估器分离正确性与性能闭环 | `internal/search/archive.go`（MAP-Elites 多岛）、`docs/evaluator-hardening.md` | 已吸收 |
| `cao2026ksearch` | **K-Search**（`arXiv:2602.19128`, UC Berkeley） | 共演化内在世界模型，允许非单调分步重构 | `internal/search/archive.go`（`Staged` / `StagingTTL`） | 已吸收 |
| `zhang2025accelopt` | **AccelOpt**（`arXiv:2511.15915`, MLSys 2026） | 慢–快核对照经验库（Optimization Memory） | `internal/datarsi/`（`slow_fast_pairs`） | 已吸收 |
| `wiedemann2026kernelfoundry` | **KernelFoundry**（`arXiv:2603.12440`, Intel/ISL） | 硬件感知进化式算子搜索 | `internal/evo/` | 已参考 |
| `jia2026harness` | **When Does the Harness Matter**（`arXiv:2612.36303`） | 11 套搜索 Harness 对比与停滞期多样性存档回切（5-gram Jaccard） | `internal/search/archive_pivot.go` | 已吸收 |

---

## 二、硬件画像、编译与微架构优化

| BibKey | 框架 / 论文（标识 · 许可） | 核心思想 | 本仓落地模块 / 代码路径 | 状态 |
| --- | --- | --- | --- | --- |
| `tschand2025swizzleperf` | **SwizzlePerf**（`arXiv:2508.20258`） | 显式注入 XCD/L2 分区拓扑推导空间工作组 Swizzling 与 `GROUP_SIZE_M` | `crates/karsi-core/src/profiler.rs`（`ArchSpec.num_l2_partitions`）、`internal/verify/client.go`、`internal/memory/hardware.go`、`hardware/profiles/*.json`、`kb/curated/dsl-triton-xcd-l2-spatial-swizzle.json` | 2026-12-27 新吸收 |
| `li2025tritonforge` | **TritonForge**（`arXiv:2512.09196`, `RLsys-Foundation/TritonForge`） | Profiling 停顿驱动的 Triton AST/结构级改写与 SFT+RL | `internal/codeslice/anchor.go`（stall-to-AST/span 映射规则） | 2026-12-27 新吸收 |
| `ye2026cake` | **CAKE**（`arXiv:2608.12629`） | 编译器–Agent 协同诊断与降级 IR 检查 | `crates/karsi-core/src/diag.rs` | 已吸收 |
| `chen2026pairv` | **PAIR-V**（`arXiv:2612.23059`） | 探针引导的 IR 差分、WAR/WAW 伪依赖诊断与 F1–F5 机会标签 | `crates/karsi-core/src/diag.rs`（`diff_lowered_ir`）、`internal/mcp/handlers_diag.go`（`diag_ir`） | 已吸收 |
| `biglari2026intersm` | **Inter-SM Synchronization**（`arXiv:2612.37482`） | H100/B200 `.cluster`/`.gpu` fence 与 DSM/TMA `cp.async.bulk` 竞态实证 | `kb/curated/sm90-sm100-cluster-sync-and-war-trap.json` | 已吸收 |
| `dege2025flashmlaetap` | **FlashMLA-ETAP**（`arXiv:2506.01969`） | 高效转置注意力流水与防作弊边界 | `kb/flash-mla-etap-and-anti-cheat.md` | 已吸收 |
| `wu2025mpk` | **Mirage Persistent Kernel (MPK)**（`arXiv:2512.22219`） | SM 级任务图与持久 Megakernel 调度 | `crates/karsi-core/src/megakernel.rs`、`internal/search/schedule_plan.go` | 已参考 |
| `he2025cuasmrl` | **CuAsmRL**（`arXiv:2501.08071`, CGO 2025） | SASS 汇编级强化学习指令重排（本仓仅借停顿归因，不做闭源汇编在线 RL） | `crates/karsi-core/src/profiler.rs` | 仅参考（未做 SASS RL） |

---

## 三、评测防作弊、Oracle 与基准

| BibKey | 框架 / 论文（标识） | 核心思想 | 本仓落地模块 / 代码路径 | 状态 |
| --- | --- | --- | --- | --- |
| `ouyang2025kernelbench` | **KernelBench**（`arXiv:2502.10517`） | 分级 GPU 算子优化基准与 `fast_p` 指标 | `examples/adapters/kernelbench-bridge.json` | 已接入 |
| `zhang2026kernelbenchverified` | **KernelBench-Verified**（`arXiv:2607.16241`） | 隐藏测试与基线修正揭露伪加速膨胀（`1.43x -> 0.88x`） | `docs/evaluator-hardening.md`、`crates/karsi-core/src/oracle.rs` | 已吸收 |
| `lange2025robustkbench` | **robust-kbench**（`arXiv:2509.14279`） | 对抗验证与校验器自身突变测试 | `docs/evaluator-hardening.md`、Variant Zoo 自检 | 已吸收 |
| `lin2026solexecbench` | **SOL-ExecBench / SOLAR**（`arXiv:2603.19173`） | 相对硬件物理光速上限（SOL）的归一化评判 | `internal/campaign/sol.go`、`internal/search/campaign_solpi.go` | 已吸收 |
| `xing2026flashinferbench` | **FlashInfer-Bench**（`arXiv:2601.00227`, MLSys 2026） | 面向真实 LLM 推理 trace 的隔离评测体系 | `internal/bench/bench.go`（`ImportFlashInferTrace`）、`examples/flashinfer_trace_adapter/` | 已接入 |
| `zhang2025dgm` | **Darwin Gödel Machine**（`arXiv:2505.22954`） | 自修改代理篡改评测标记引发假阳性警示 | `docs/evaluator-hardening.md`、战役脚本哈希封存 | 已吸收 |

---

## 四、经验记忆、RSI 飞轮与后训练 RLVR

| BibKey | 框架 / 论文（标识） | 核心思想 | 本仓落地模块 / 代码路径 | 状态 |
| --- | --- | --- | --- | --- |
| `chen2026kope` | **KOPE**（`arXiv:2608.25570`） | 经验图记忆与自演化算子工作流 | `internal/datarsi/`、`internal/rsi/` | 已吸收 |
| `li2026procevo` | **ProcEvo**（`arXiv:2612.36225`） | 过程信用归因、反自证抑制与历史峰值突破门控 | `internal/datarsi/process_credit.go`、`internal/search/campaign_rsi_bridge.go` | 已吸收 |
| `baronio2025kevin` | **Kevin-32B**（`arXiv:2507.11948`, Stanford & Cognition） | 多轮环境反馈 RL（编译报错→数值→提速）与跨步折扣 | `internal/memory/export_rlvr.go`（`StepDiscount`） | 已吸收 |
| `li2025cudal1` | **CUDA-L1**（`arXiv:2507.14111`） | 对比式 RL 挖掘快慢核差异 | `internal/memory/export_rlvr.go`、`internal/datarsi/`（`slow_fast_pairs`） | 已参考 |
| `su2025cudal2` | **CUDA-L2**（`arXiv:2512.02551`） | 大规模多形状矩阵维度 RL 搜索超越 cuBLAS | `internal/memory/export_rlvr.go` | 已参考 |
| `woo2025tritonrl` | **TritonRL**（`arXiv:2510.17891`） | 分层奖励分解（HRD）与防作弊校验 | `internal/memory/export_rlvr.go`（`isAntiHackVerdict`、`milestone` 模式） | 已吸收 |

---

## 五、统计剪枝与不确定性量化（UQ）

| BibKey | 框架 / 论文（标识） | 核心思想 | 本仓落地模块 / 代码路径 | 状态 |
| --- | --- | --- | --- | --- |
| `angelopoulos2024crc` | **Conformal Risk Control**（`arXiv:2208.02814`, ICLR 2024） | 单调有界损失的有限样本风险控制（CRC） | `crates/karsi-core/src/uq.rs`（`ConformalRiskCalibrator`） | 已实现 |
| `waudbysmith2024betting` | **Betting E-Process**（`doi:10.1093/jrsssb/qkad009`, JRSSB 2024） | 任意时刻有效的 Fractional-Kelly 投注鞅检验 | `crates/karsi-core/src/uq.rs`（`BettingEProcessMonitor`） | 已实现 |
