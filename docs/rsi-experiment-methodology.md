# 算子优化与系统演进的方法论与作业流程

本文整理 `kernel-agent-rsi` 在 NVIDIA L4（`sm_89`）与 A100（`sm_80`）、AMD RX 7900 XTX（`gfx1100`）以及国产 C600（MACA）上的实战总结，涵盖超百场算子自动优化实验与 21 个 RDNA3 手工精调算子验证过的方法论、搜索与测量方法、微架构经验以及标准作业流程。每条规则都对应真实的故障记录和仓库现役检查脚本。

---

## 核心方法论

### 外部 coding agent 与确定性控制面分离

外部 coding agent（Claude Code、Codex、Antigravity）只负责阅读评测反馈和修改 kernel 源码；Go 主程序 `bin/kernel-agent-rsi` 与 Rust 校验程序 `karsi-verify` 统一负责静态检查、隔离运行、配对计时、SQLite 记录和经验入库。全仓按 `docs/arch-contract.json` 保持 `L0→L4` 下三角单向依赖，并把六类基础能力集中到各自唯一的包内：

| 层级与核心包 | 职责范围 | 唯一实现位置 | 越界红线 |
|---|---|---|---|
| 校验与执行层（`L0 verify/proc/probe` + `L1 adapter/funnel`） | 静态词法检查（T0）、数值与反作弊校验（T1）、配对计时（T2）、新随机种子复测（`confirm`）、进程组隔离与硬件探针 | `crates/karsi-core`、`internal/proc`、`internal/probe`、`internal/funnel` | 把不同时段的未锁频耗时直接相减；导出未获 `CONFIRMED` 的 kernel；在其他包直接调 `os/exec` 或显卡命令行 |
| 实验控制与网关调度层（`L2 gateway/scheduler` + `L3 search/mcp`） | 锁定初始文件哈希、分配配额与多起点任务、快速校验后自动进入全量评分、跨区间路由拼接、跨进程 `flock` GPU 锁与唯一出站 LLM 网关 | `internal/store`（`.karsi/campaigns.db`）、`internal/gateway`、`internal/scheduler` | 绕过网关直接发起 LLM HTTP 请求；运行中途动态增删 MCP 工具表破坏 prefix cache；新增平行的 CLI 子命令或参数 |
| 知识与策略沉淀层（`L0 kb/memory` + `L1 datarsi/rsi`） | 从已确认的提交记录提取前后提速对比样本与带边界的知识卡，执行同题屏蔽与负贡献淘汰 | `kb/`（含 `kb/curated/*.json`）与 `internal/store/promotion.go`（`PromoteGain`） | 把特定微架构参数写进 `SKILL.md`；让未过终审复核或缺少证据的结论绕过 `PromoteGain` 直接写入记忆库 |
| 架构与集成检查层（`scripts/` + `L1 harness`） | 检查下三角依赖、全程序类型可达、跨语言接口对齐与 token 账单一致性 | `arch_lint.sh`（A1–A10）、`real_boundary_audit.sh`（C1–C19）、`spec_lint.py` | 只检查 import 方向却放过旁路命令充当假调用方、零读取死表、静默吞错分支或恒得满分的占位测试函数 |

后续吸收的无冲突机制都在既有主路径（`campaign start/next/submit/finish/run`）上默认自适应启用，不再增加 CLI 子命令或可选 flag。

### 按确定性从高到低固化改进

同一类流程摩擦或模型失误跨两场以上实验重复出现时才立项修改系统，并优先往确定性更高的代码层下沉（`tool_code > guard > lint > gate > kb > prose`）：

1. 在工具接口层（`tool_code`）直接消除多余往返和参数误用。例如 `purpose="quick"` 配合 `auto_promote=true` 一次调用完成快速校验与零配额全量评分；`kb_get` 在根目录边界内遇到非路径简写时自动回退到实验配置的知识库目录；`diag_ir` 自动查找 Triton 嵌套 hash 缓存子目录；未知的摩擦分类归入 `other` 保留记录并当场返回已有解法。
2. 在搜索控制层（`guard`）阻断结构性退化和工作区污染。例如提交记录连续 3 次正确但慢于父节点（`PASS_SLOWER_THAN_PARENT`）时强制提示切换并行结构；只要 `n_spills > 0`（即便当前提交拿到 `GAIN`），回执首行也置顶提示先消除寄存器溢出；`purpose="ablate"` 写入独立临时草稿而不改动工作区 `kernel.py`；`campaign_sweep` 发现工作区停留在消融草稿或未过 T0 检查时自动回退到声明的 `parent` 快照。
3. 在静态词法层（`lint`）无需占用 GPU 就在毫秒内拦住必错代码，如跨架构混写内联 PTX、顶层 `tl.constexpr` 误用或私有 launcher。消融模式只定向豁免 `KP21 triton-unlaunched-kernel`，其余检查照常生效，每条规则都配齐历史故障的正反回归样本。
4. 在物理与统计判据层（`gate`）守住测量和数值底线，包括带宽与算力双顶理论下界 `SUSPICIOUS_TOO_FAST`、`cand_err / ctrl_err` 误差倍率、带近零 RMS 下界的偏置显著性检验、大张量 `2^k` 指数平移满量程采样，以及编译超时 `compile_timeout_sec` 的独立报错。
5. 只有无法写成代码检查而不误伤合法 kernel 的硬件规律，才写进 `kb/` 知识卡，并写清目标 `arch`、编译器版本、硬件原因、失效反例和 `derived_from` 来源算子；`skills/kernel-agent-rsi/SKILL.md`（≤6 KiB）只写与硬件无关的操作协议。

### 先校准量尺再看实验绿灯

审计输出 `passed=true` 只代表已写进代码的断言没有报错。在比较优化效果之前，必须先单独核验测量工具本身：

1. 会话被 wall-clock 预算终止时，上游 CLI 不会输出末尾的 `result` 用量事件，如果审计两边都读同一份会话日志就会得出 `0 == 0` 的假通过。因此 `internal/gateway` 必须逐次请求记录响应 token，会话中断时用网关账单补齐，再与外部代理日志核对（比值落在 `0.98–1.02`，任一侧为 0 则审计失败）。
2. 未锁频的 RX 7900 XTX 空闲 10 秒后会降频。耗时 2.4–3.8 ms 的慢 baseline 在单次运行内能自行把显卡频率拉起来，而 37 µs–0.54 ms 的快 kernel 运行太短来不及爬频，直接被低频测成 61–81 µs 和 1.16 ms，造成 16%–23% 的系统性偏差。所有计时路径在采样前都必须先让 GPU 满载预热 200 ms 进入工作频段。
3. 阶段消融如果因为编译失败或数值不过关而没测出耗时，`marginal_gain_pct` 必须记为 `null` 并附上失败原因，不能默认记成 `0%` 与真无收益混淆。
4. 检验自主搜索或跨算子迁移效果时，必须开启 `kb_holdout_same_task=true`，对 Markdown 和自动提炼的 JSON 卡片统一按 `derived_from` 隐藏同题线索，并在启动回执里列出命中的同题卡。
5. 同一张显卡上如果有外部手工测试脚本或长达 170 秒的 Triton 编译占用 `/tmp/karsi-gpu-locks-0/gpu-0.lock`，等待锁的时间会被算进实验的 wall-clock 预算（实测单场曾阻塞 396–475 秒）。正式对比实验必须在独占空闲卡上运行，并配置 `compile_timeout_sec: 60` 及时释放超时编译锁。

### 白盒五段因果闭环与二维物理相图

只看“起点 → 终点确认加速比”的黑盒汇总，会把硬件物理悬崖、检索命中质量与墙钟截断混成看似随机的双峰方差。`rsi audit --format json|md|html` 通过读取只读 SQLite 中的 `campaign_submissions` 与 `campaign_sources`，把每一步提交拆成五段可验证的因果链：

1. **触发信号与注入上下文**：记录当前 `n_regs`、`n_spills`、`physical_roofline_pct` 以及当步实际注入的 `injected_context_json`（`kb:*`、`kb_idx:*`、`pb-*`、`hw_get:*`）。
2. **结构假设与 AST 拓扑差分**：离线正则提取源码拓扑（`single_cta_fused`、`two_pass_materialized`、`split_kv_2stage`、`persistent_grid`、`bucket_router`、`cuda_native`）、动态循环数 `for ... in range(...)`、`tl.static_range` 展开数、`tl.dot`/`tl.trans` 次数、`BLOCK_*`/`num_warps`/`num_stages` 与缓存修饰符，并生成相对父节点的紧凑关键行 diff。
3. **编译器物理响应**：计算 `n_spills` 与 `Δspills`，标记溢出崩塌（`Δspills <= -500` 且提速 `>=15%`）。
4. **分桶延迟迁移**：记录各 shape 加速比与 `quick → score` 同哈希符号翻转（`quick_score_flip`）。
5. **搜索状态裁决与知识归因**：标注每步因果角色（`root_anchor`、`breakthrough`、`spill_collapse`、`kb_guided_breakthrough`、`local_refinement`、`slower_probe`、`quick_win_void_cutoff`、`quick_score_flip`），并按注入引用跨场统计暴露步数、正收益步、消溢步（`≥256B`）与退化步。

在 RX 7900 XTX（`gfx1100`）`mla_paged_decode` 全部 12 场 `600s` 实测（`ab3` + `ab3-merged`，131 次提交，12/12 `CONFIRMED`）上，白盒审计将表面双峰（`34.6x–44.0x` 对 `95.7x–130.9x`）无重叠地分解为三道乘性物理门：

| 物理区态（由白盒自动分类） | 场数 | 确认加速比 | 关键物理约束 |
|---|---:|---:|---|
| `single_cta+high_spill` | 1 | `34.57x` | 未做序列切分且 `n_spills=1084B` |
| `split_kv+high_spill` | 3 | `39.22x–43.99x` | 已做 Split-KV，但确认 champion 的 `n_spills=1780–3084B` 锁死在低档 |
| `two_pass_hbm_ceiling` | 1 | `42.75x` | 写出 `[H, T]` 中间 logits 至 HBM 消除了溢出（`0B`），但受显存往返带宽封顶 |
| `single_cta_occupancy_ceiling`（中间态） | — | `48.63x–51.88x` | 零/低溢出（`0–56B`）但缺 Split-KV，小 batch 下 96 CU 占空比不足 |
| `split_kv+mid_spill` | 1 | `95.69x` | 循环外预转置 Q 将溢出降至 `1336B` |
| `split_kv+spill_free` | 6 | `110.38x–130.89x` | Split-KV + 在线 Softmax + 动态分块将 `n_spills` 压至 `0–172B` |

同时，白盒单步归因直接暴露了三类端到端黑盒混杂因子：

- **截止线截断已验快核（`deadline-void-score-cutoff`）**：12 场中出现 2 次（`kbab3-r3` `s06` `124.91x → s07 void`，回退确认 `39.22x`；`kbab3m-r5` `s13` `129.97x → s14 void`，回退确认 `122.70x`）。单场 `kbab3-r3` 的截断直接抹平了 `3.18x` 已验证提速，使端到端高档命中率少算 1 场。
- **反应式消溢检索漂移（`reactive-kb-spill-mismatch`）**：`kbab3m-r2` 出现 `n_spills=2500B` 后，反应式检索词面命中了 `shared-memory-swizzling` 与 `rdna3-prefix-scan-and-stream-compaction`，未路由到动态分块消溢卡（`dynamic-ktile-vs-static-range-spill`），导致模型停留在 `41.15x`。
- **单步知识效力与首轮方差分离**：按注入引用统计，`dynamic-ktile-vs-static-range-spill` 暴露 7 步、5 步正收益、3 步消溢（最佳 `+221.1%`），而无卡组若前两轮碰巧生成 `Split-KV` + 动态 K 循环同样达 `122.7x–128.4x`。后续系统改进优先把“末尾 `score`/`confirm` 动态缓冲”与“高溢出绑定消溢卡路由”下沉到 `internal/search`。

### 全链路正向可达与唯一正例入库点

单向下三角分层只能拦住下层反向 import 上层，拦不住上层切换入口后把下层晾成无人调用的孤岛，也拦不住旁路调试命令充当假调用方掩盖主流程断链。仓库在提交前固定强制三项闭合检查：

1. `ast_boundary_check.go`（`C9`/`C12`）以主实验入口 `cmd_campaign_run.go` 和 `internal/search` 为起点做 `go/types` 包级可达分析，排除 `cmd_rsi.go` 等旁路命令的伪见证，确认配置表面、在线策略更新、经验提炼、路由状态及所有落盘文件在主链路上既有写方又有读方，且读写作用域键（如 `"global"` 与 `campaignID`）一致。
2. MCP 工具的 JSON Schema 参数与 Go Handler 读取字段保持双向对齐（`C16`），Go IPC 请求码、`ArchSpec` 结构体字段与 Rust `karsi-verify` 定义逐项双向对齐（`C17`），数据提炼与原子写文件严禁静默忽略错误（`C15`）。
3. 所有正向经验（包括 `verified-evidence` 与 Playbook 正向条目）只能通过 `store.PromoteGain` 在实验正常关闭且终审复核通过后写入（`A10`），强制绑定证据哈希并支持 `RevokeGains` 一键级联撤回，由 4 套固定种子随机属性测试持续校验。

---

## 工程与搜索方法

### 多起点折半搜索与跳出局部最优

单场长预算搜索很容易被首轮选中的并行切分方式锁死上限（例如 `dsa` 一路困在 Split-D 局部最优，或 `cdro` 连续 8 次微调都慢于父节点仍不换思路）。`campaign run` 利用原位上调预算在既有入口内编排两阶段折半搜索：

1. 前半程启动 $K$ 个（如 3 个）短预算起点，分别分配与具体算子无关的正交并行结构种子（按输出块并行加动态循环累加、两阶段拆核归并、按一维特征或头切分），各自独立探索。
2. 阶段一到期后暂停而不触发收尾复测：落后起点走 `Finish(Stop+Abandon)` 关闭，省掉多余复测并保留完整审计记录；优胜起点通过 `ExtendCampaignBudget` 原位单调上调预算，保留原有工作区文件与对话上下文集中深挖后半程，最后统一做一次新种子 `confirm`。在 RX 7900 XTX 的 `chunk_delta_rule_output` 实测中（`3×600s + 600s`，开启同题屏蔽），3 个起点在阶段一全部消除了寄存器溢出并超过同日单场的 `5.78x`，优胜场最终复测确认达 `11.01x`（`n_regs=246, n_spills=0`），代价是总加权 token 增至单场的 `2.71x`（`1.83M` 对 `675.5K`）。
3. 连续 3 次提交都比父节点慢时，系统自动置顶注入 `pivot-structure-after-three-slower` 提示强制更换并行结构；只要编译报告 `n_spills > 0`，回执首行就置顶 `PRIORITY SPILL FIX`，提示改用动态 K 分块并警告 `tl.static_range` 编译展开风险。

### 思考常开下的预算配比与首轮小步探路

所有模型请求（主实验会话、超长恢复轮、截止前窗口与离线卡片提炼）全程保持思考开启，强度设为 `high` 或 `medium`，禁止用 `thinking=disabled` 换取速度。当接近 wall-clock 截止窗口，或上一轮耗尽 `max_tokens` 仍未发出工具调用时，网关只把下一轮的思考强度调到 `medium`，确保工具调用按时返回。

对开启深度思考的 `glm-5.3` 与 `deepseek-v4.1-flash`，360 秒预算配 32K 输出上限经常在首轮思考时就耗尽预算导致零提交；常规单场实验应给足 `900s–1800s` 与单次 `65536` 输出 token 上限。同时在开局 prompt 中要求首轮先提交一次最小可运行改动，先拿到真实的 `n_regs`、`n_spills` 和各 shape 耗时再展开大改。真实首请求 6 次重放显示，加上这一句引导后，用满 `32,768` 输出 token 的比例在 `high` 下从 `5/6` 降到 `1/6`，在 `medium` 下从 `4/6` 降到 `1/6`；`glm-5.3` 900 秒 `dsa` 实验的最终确认加速比从旧 prompt 的 `4.30x` 升至 `20.61x`（`n=1`）。

### 同会话交替 ABBA 终审与未改动路径对照

跨版本或跨方案裁决一律放在同一个常驻评测进程内跑四轮正反交替 ABBA/BAAB，每次采样前对不低于两倍片上 L2（或 Infinity Cache）容量的非零缓冲区执行只读归约清缓存（避免脏缓存行在计时窗口内触发 DRAM 回写停顿），并执行 200 ms GPU 稳态预载，抵消热漂移与先后顺序误差。

结果汇总表同时列出相对 `reference.py` 的几何平均加速比、相对 `torch.compile` 或既有公开强核的净增益、最差单个 shape 的头对头比值、加权 token 与 GPU 秒数；未拿到 `CONFIRMED` 的场次统一按 `1.000x` 回退 baseline 计入几何平均。如果某个方案只在部分大 shape 上启用新 kernel、其余小 shape 走原代码（例如 FP8 预填充只在 2 个大矩阵换新解码器），必须把未改动 shape 的双向波动单独列作运行噪声参考，不能把未改动路径上的随机涨落算成新代码的贡献。

### 分级快速校验与跨区间静态路由拼接

提交大改前先调免费的 `ablate`（前 12 次不扣配额，4 对交替计时加 `DCE_SUSPECTED` 死代码检测）摸清待优化阶段的真实耗时占比。日常迭代调用 `purpose="quick", auto_promote=true` 测量纯 kernel 的 `gpu_event_us`、编译资源和边界用例，变快的候选不扣配额直接进入全量 `score`；全量 `score` 先跑 3 对平衡窗口，只对 `NOISY` 或 `INCONCLUSIVE` 的 shape 补跑配对；结束时 `campaign_finish` 先剔除拖慢耗时的局部改动，再换新随机种子和独立子进程跑 `confirm`（宽张量算子预先在评测目录生成只读输入映射文件，省去 16 个隔离进程重复初始化几百兆随机张量的长尾耗时）。

不同候选各自擅长不同输入大小时，`campaign_sweep(mode="synthesize")` 先按编译产物 `.text`/`.hsaco` 去重（剔除无循环 kernel 上只改了死参数 `num_stages` 的相同机器码变体），禁止生成针对测试集特定尺寸的精确查找表 `EXACT_SHAPE_ROUTE`，只允许按行数、序列长或字节量等单调物理阈值切分。常驻进程只校验拼接路由代码的 T0 规则与全量正确性，预期加速比统一在同一套冷缓存 T2 延迟矩阵上计算（15 µs 以内的短 kernel 先做邻点三点中位平滑），达标后送入配对 `score` 定夺。若某个候选在 `quick` 变快而在全量 `score` 因小 shape 退化被判输，只要它在任一物理区间赢过父节点 `5%` 以上，系统回执就直接引导它与父节点做区间拼接。

### 经验库防污染隔离与容量上限淘汰

离线提炼卡片前先剔除 `NOT_CONFIRMED`、`VOID`、`CONTROL_ONLY`、`provisional` 以及未通过原始提交表核对（`trace_verified=false`）的记录。在线策略池保持硬容量上限 $C=24$，累计满 $N_{\min}=20$ 次试验且净贡献 $\hat{c}(s) \le -0.10$ 的条目自动淘汰；任何增加常驻 prompt 字节数的改动都要过 `CheckCandidateEfficiencyGate`，拦住总 token 上涨但胜率不涨的变更。

### 大改动前置下三角规格与表面反扫

改动 6 个文件以上，或触及存储、网关、调度器与评测判据时，动手前先写不超过 60 行的 `specs/YYYY-MM-DD-*.md`（活跃规格不超过 2 份），引用 `docs/arch-contract.json` 排出下三角设计矩阵，并用 `spec_lint.py` 检查两件事：凡是删除或改名参数与目录的规格必须附上全仓残留字符串反扫命令（`W1`），凡是新增持久化字段或表的规格必须在验收条件里写清跨连接写读闭环（`W2`）。

---

## 跨架构算子与评测经验

### GPU 微架构与 Triton 编译器边界

| 主题 | 已验证规律与实测效果 | 失效边界、反例与编译器陷阱 |
|---|---|---|
| 循环展开与寄存器溢出 | `gfx1100`（上限 256 VGPR）跑 `cdro` 时改用动态 `for k0 in range(0, K, BLOCK_K):`（`BK=64, num_stages=1`）并立刻执行 `tl.dot`，VGPR 从 256 降到 222–246，`n_spills` 从 528–1620B 归零，确认提速达 `8.62x–11.01x` | 写成 `tl.static_range` 会触发 LLVM 完全展开，把多轮迭代的 `q, k, h` 同时留在活跃区间，溢出反而暴涨到 `1620B` 造成假阴性；`topk_filter` 二分查找写成 `while lo < hi:` 在 ROCm Triton 3.5.1 下 VGPR 从 136 涨到 216（慢 `1.36x`），应写成有界 `for _ in range(32): if lo < hi:` |
| 共享潜在 KV 的切分方向 | DeepSeek MLA 与 DSA（16 个头共享 512 维 `ckv` 与 64 维 `kpe`）按序列或有效索引块做 Split-K / Split-KV，空块只写统计量立即退出，单次读取 `kc` 同时用于 `(K@Q^T)` 和 `(P^T@V)`，再用轻量 kernel 做 LSE 归并（`dsa` 手工组合 `32.97x`、模型搜索 `20.61x–23.20x`；分页 MLA `116.6x`） | 按特征维做 Split-D（如 8 个 `D_CHUNK=64` 线程块）会让每个线程块重复扫描全部 2048 个 key，造成 8 倍重复搬运 `ckv/kpe` 和重复计算 `QK^T`，大 shape 慢 `2.6x–3.4x`；短上下文（如 Atrex MLA）照搬重型分页 Split-KV 会被额外启动和归并开销拖慢到 `0.89x` |
| WMMA 占空比与连续内轴访存 | `gfx1100` 矩阵乘与 MoE 用 `64×128×32`（`BK=32`）配 `num_stages=2` 和 `waves_per_eu=2` 替代 `128×128×64`，`block_scaled_mm` 溢出从 1376 降到 86、LDS 从 32 KiB 降到 2 KiB，较原生 Triton 提速 `7.84x`（留出集 `8.32x`），原样迁移到 `fused_moe` 后溢出从 288 降到 0/3（留出集 `1.39x`）；非连续轴一律先沿连续最后一维载入再调 `tl.trans()`（`unified_attention` 快 `2.13x`） | ROCm Triton 3.5.1 在多切分不规则 GQA 解码中存在错编译边界，`tl.dot(p[16, 16], tl.trans(v_t[128, 16]))` 会算出 `max_abs_err=1.77` 的错误结果，把 `v` 直接按 `[16, 128]` 载入后误差回落到 `0.0078`；分页注意力用向量 `blks[None, :]` 跨多物理块 gather 会退化并产生 844 溢出，应按标量物理块号逐步读取 |
| 缓存修饰符 `.cg` 与网格组织 | `gfx1100` 单次流式读写超过 32 MiB（`rms_norm`、`silu_and_mul`、`per_token_group_quant_fp8`）加 `.cg` 可跑出理论峰值带宽的 83%–89%；纯带宽算子用非持久化一维行主序平铺网格（`H<=1536` 多行合并进同一线程块，宽行单行）快于持久化 `while` 循环与跨行二维网格 | `causal_conv1d`（宽度 4 重叠滑窗）给输入 `x` 加 `.cg` 会破坏 L1 重用，去掉读侧 `.cg` 只留写侧 `.cg` 可提速 `1.20x`；`rms_norm_h7168` 手工展开 7 个 1024 块去掩码在大 shape 上反而比原始掩码写法更慢 |
| 短行单波 reduction 与跨架构差异 | `E<=256` 的 MoE 门控与 `BV=8` 的 DeltaNet 状态递推保持 `num_warps=1` 单波寄存器驻留（零 LDS、零 `s_barrier`），`gated_delta_rule_update` 在 `gfx1100` 留出集快 `1.76x`、在 `sm_80` `T=8192` 达 `198.8x`；Top-K 必须在 `exp` 之前的原始 `fp32` logit 上选取并按最小下标消歧 | 写二维 `[BLOCK_M, E]` 配 `num_warps>1` 会被 Triton `BlockedEncoding` 沿 `axis=1` 拆分线程束，凭空多出 96 条 `ds_*` 指令和 58 次 `s_barrier`（退化 36%）；`gfx1100` 用 `uint64` 打包数值与反相下标跑单次 `tl.max` 快 `6%–18%`，但 `sm_80` 没有原生 `max.s64`，改用双 32-bit `return_indices=True` 反快 `5.3%–11.0%`；DeltaNet 用双 FP16 残差 WMMA 做块状 WY 递推在 `T=8192` 因 6 个 FP32 缓冲反比单波递推慢 `2.47x` |
| 低精度位操作与高动态范围残差 | 无原生 FP8 转换指令的 `gfx1100` 与 `sm_80` 用无分支 IEEE-754 位操作编解码（量化侧次正规数加 `8192.0` 对齐并清零符号位防 `0x80` NaN，反量化侧 16-bit 移位加偏置映射为 FP16/BF16 并把缩放因子提至循环外）零溢出提速 `1.21x–1.69x`；超 `30,000:1` 抵消场景用三段 BF16 RNE 残差分解恢复 24-bit 精度 | 低精度位映射必须跑过全部 256 个 FP8 码点验证；`unified_attention` 把预缩放后的 `q` 存成 BF16 或用 BF16 算 `P@V` 会在 1.7 亿元素里出现 1-ULP 超限（`0.01562 > 0.01`），需用 FP32 缩放 `QK` 配 FP16 WMMA `P@V`；`fused_moe` 的 SwiGLU 中间结果存 BF16 在 `atol=1e-4` 下漂移 `1.3e-4`，需改存 FP16 |
| C600 / 64-lane 驻留与无分支访存 | 64 KiB LDS 预算下把单线程块压到 `≤32 KiB` 可恢复双块驻留；复用同一块输入缓冲串行算 `R=2` 个输出块省 25% 搬运；128-bit 对齐操作数跳过 LDS 直入寄存器片段；DSA 的 `-1` 无效下标先无分支钳制到合法地址加载再在打分时用 `-inf` 屏蔽以保住软件流水；共享 KV 维度映射到 `blockIdx.x` 快轴提升 L2 命中 | `R=4` 极易触发 256 VGPR 溢出；改编译选项或调度写法后先比对最终 MIR 或 `.text` 字节码，机器码未变直接停止上机测试；无分支钳制加载必须补齐越界与 `NaN` 毒化测试 |

### 评测环境与并发运行经验

1. 超过 `2 GiB` 的四维张量严禁使用 `w[finite_mask]` 布尔索引（PyTorch `at::nonzero` 会分配 `[N, 4] int64` 坐标张量，瞬间放大 8 倍占满 `17.4 GiB` 显存触发 OOM），统一改用 16M 元素一维分块 `torch.where`。
2. 采集编译资源时必须直接读取当前目标的 `CompiledKernel` 对象；多个候选共用缓存目录时，扫描目录可能误读历史二进制的最大值。同时注意 ROCm Triton 报告的 `n_spills` 是 HIP 每线程局部存储字节数除以 4，反映静态栈空间而非动态访存次数。
3. 校验初始锁定清单跨目录重映射 `--root` 时，只能匹配受管实验根目录前缀，不能用 `strings.LastIndex(path, "/<campaign-id>/")` 截取，否则外部适配器所在父目录恰好与实验同名时会被误判为本地文件缺失。
4. 排队等待 GPU 锁的空闲进程如果提前拉满 CPU 线程会导致宿主机 SSH 卡死，应当在拿到锁之后再唤醒计算子进程并限制 OpenMP 线程数；Windows `winHome` 上跨 WSL 的长任务统一通过 WMI 启动，防止 SSH 断开时连带终止实验进程。
5. **跨算子记忆负迁移边界**：`playbook_bullets` 若不按算子族隔离，在严格同题屏蔽 ABBA 实测中（`winHome` `track4-harness-blind-1226`）呈现明显两极分化——`moe_count_and_sort` 大幅受益（`113.48x -> 421.65x`, H2H `3.398x`），但把 `mla_decode`/`lds_residency` 条目注入到纯访存/RoPE 算子时发生负迁移（`fused_qkv_rope` H2H `0.679x`，`reshape_and_cache` H2H `0.800x`）。此类经验池必须与 `kb/` 的三档证据体系分开治理。
6. **等 GPU 锁耗时剥离与官方口径边界**：跨进程排队等待 `gpu-*.lock` 的耗时单独记入账本字段 `gpu_lock_wait_ms`（及 `scheduler_jobs` 对应计量槽位），从战役净墙钟 `WallMillis`、启动器死线与 `GPUMillis` 预算中扣除，避免外部占卡导致实验提前超时。内部评测路径启用 200 ms GPU 预载以消除未锁频卡降频偏差；**官方适配器保持原始口径不加预载**，以免偏离官方评分基准。

---

## 标准作业流程

### 流程 1：系统功能开发与检查升级

1. 开工先判分档：1–2 个文件且有复现的 bug 直接改；3–5 个文件先写 5 行契约；6 个文件以上或涉及存储、网关、调度器与评测规则时先写 `specs/YYYY-MM-DD-*.md`，排好下三角设计矩阵并跑过 `spec_lint.py`（含 `W1` 残留字符串反扫和 `W2` 写读闭环）。
2. 多会话并行修改同一仓库时建立独立 `git worktree`，复用既有六大基础包，不新增 CLI 子命令和 flag。
3. 新增静态检查或审计规则必须附带真实的历史故障样本，在 `--selftest` 中验证坏样本报错、好样本放行。
4. 本地依次运行 `make test`（`-timeout 120s`）、`make test-race`（覆盖 `./internal/... ./cmd/...`）和 `make check`（`A1–A10`、`C1–C19`、`go vet`、`karsi-verify leak-check .` 零命中、`demo`），只暂存自己负责的文件提交并直接推送 `origin/main`。

### 流程 2：真机对照实验与终审交付

1. 打包前确认 `git status --porcelain` 为空，校验包内 `MANIFEST.kb_cards_count` 与 `kb list` 数量一致；在目标显卡机上确认没有外部脚本争抢 `gpu-0.lock`，跑一次零 token 的适配器自检。
2. 对照组与实验组锁定同一台机器、同一个模型、同一份 `reference.py`、相同的思考强度和预算（建议 `≥900s`、`64K` 输出、`compile_timeout_sec: 60`、`kb_holdout_same_task: true`），挂上外部代理层 HTTP 计量日志后通过 WMI 启动。
3. 每场结束后运行 `campaign audit`，核对锁定文件零篡改、`evaluation_count > 0`、`thinking=disabled` 次数为 `0`，且数据库加权 token 与代理层计量的比值在 `0.98–1.02` 之间。
4. 只导出 `CONFIRMED` 状态的 kernel（未确认场次按 `1.000x` 回退计分），在同一个常驻进程里对 `reference`、`torch.compile`（或公开强核）及对照版本跑四轮 128 MiB 冷冲刷加 200 ms 预热的交替 ABBA；报告写明样本数 `n`、最差单 shape 比值、token 与耗时开销以及未触发的机制，最后跑通 `research-report-audit.py` 与 `kernel-agent-rsi lint retro`。

### 流程 3：实验轨迹复盘与系统演进

1. 用只读命令 `kernel-agent-rsi rsi audit --db <dir> --format json|md|html --out <path>`（`mode=ro, query_only=ON`）汇总漏斗、白盒因果 DAG、代码拓扑差分、注入知识归因、截止线 `void` 截断与反应式消溢检索漂移；按需加 `--rubrics --campaign <id>` 诊断单场规则命中，全程不以写模式打开历史实验库。
2. 对照 `sessions/*.log` 与 `campaign_submissions` 逐条核实摩擦报案（`trace_verified`）和新机制的真实触发次数，把未触发的功能如实标为未验证。
3. 跨两场以上重复出现的问题按 `tool_code > guard > lint > gate > kb > prose` 分配到 `docs/arch-contract.json` 对应的负责包修改，先在旧数据库上回放确认新检查能抓出原故障，再按流程 2 做同预算盲跑复验。

### 流程 4：单算子手工探顶与知识卡入库

1. 先统计真实输入的行长、有效索引密度和 shape 分布，测出框架拷贝、纯矩阵乘、空 kernel 启动与当前实现的四段延迟，用 `ablate` 算清待改阶段的最大提速空间。
2. 每次只改动一个变量，直接读取目标 `CompiledKernel` 的 `n_regs`、`n_spills`、`shared_bytes` 以及 `.amdgcn`/PTX/MIR 的关键指令数（如 `ds_*`、`s_barrier`），排除编译后机器码完全一致的无效改动。
3. 在开发 shape、留出 shape 以及边界用例（乱序索引、单元素、满容量、256 码点全集、大数值抵消）上跑匹配种子的双方向冷冲刷 ABBA，把未改动分支单独列作噪声对照，并用 `verify.py` 校验源码 SHA-256 与原始日志。
4. 把可跨算子复用的规律写成 Markdown 或 `karsi-kb-card/v1` JSON 知识卡，填齐 `arch`、硬件原因、不少于 15 字的失效反例和完整的 `derived_from` 来源算子列表，跑通 `kernel-agent-rsi lint kb kb/` 以及目标架构召回、异构架构屏蔽和 `HoldoutTask` 同题隐藏测试。

### 流程 5：跨会话交接与多层沉淀

1. 新会话开始先读 `STATUS.md`、项目 `MEMORY.md` 和 `git status`，接着未完成的具体任务往下做，保留并行会话未提交的工作。
2. 交付或停下前分层留档：把当前进度和不超过 80 字的待决定问题更新到 `STATUS.md`（全文不超过 35 行，加新行先删旧行）；把长期有效的项目事实与踩坑红线合并进项目记忆并标上 `verified: YYYY-MM-DD`；把微架构规律收入 `kb/`；把跨项目通用的开发、测试与搜索心得按 `workflow-notes` 写入 Obsidian `工作流心得/` 并通过脚本校验。
