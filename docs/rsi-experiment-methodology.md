# 分层解耦底座上的实验迭代与防断链方法论

这份文档整理了 `kernel-agent-rsi` 在 NVIDIA L4（`sm_89`）、AMD RX 7900 XTX（`gfx1100`）与国产 C600 多轮算子优化战役中验证过的实验迭代与底座自演进方法。每条约定都来自真实踩过的故障和现役代码门禁。

## 四层职责切分

外部编码 agent 负责写内核，底座负责定界、测量、记账与经验提炼。改动落位前先按职责归入对应层级。

| 层级 | 职责边界 | 单一真源 | 越界红线 |
|---|---|---|---|
| 实验与评测层（`L0 verify` + `L1 adapter/funnel`） | 静态词法检查（T0）、正确性与反作弊（T1）、配对计时（T2）与鲜种复测（`confirm`） | `crates/karsi-core`、`internal/funnel` 与封存适配器 | 跨时段无锁频耗时直接相减，或导出未过 `CONFIRMED` 的内核 |
| 战役控制与工具层（`L3 search/mcp` + `L1 campaign/tools`） | 封存基线、分配配额、快筛升格、单调物理分桶合成与带内摩擦记录 | `campaigns.db` 三张战役表 | 合成测试集精确形状字典 `EXACT_SHAPE_ROUTE`，或中途动态增删 MCP 工具表破坏前缀缓存 |
| 知识与策略沉淀层（`L0 kb/memory` + `L1 datarsi/rsi`） | 从已确认轨迹提炼快慢代码对、带边界卡片并执行淘汰 | `kb/`（含 `kb/curated/*.json`）与 `playbook_bullets`，`SKILL.md` 只保留硬件无关协议 | 把特定微架构规则双写进 `SKILL.md` 与 `kb/`，或让未确认记录进入跨代提炼 |
| 架构与集成守卫层（`scripts/` + `L1 harness`） | 校验下三角依赖、正向调用链闭合、整轨 Token 成本与代码格式 | `docs/arch-contract.json`、`arch_lint.sh`（A1–A7）与 `real_boundary_audit.sh`（C1–C7） | 只查导入方向却留下零读死表、只算不发提示或同义反复的占位评估桩 |

## 实验迭代五步闭环

单轮快速验证预算控制在 15 分钟以内（单算子 5 至 8 次提交，墙钟 300 至 400 秒）。

### 干净打包与双哈希封存
发包前工作区必须保持 `git status --porcelain` 干净，禁止带 `vcs.modified=true` 的脏二进制上机，并在装有 PyTorch 与目标驱动的机器上先跑过适配器自测。战役启动时锁死基线源码、评测脚本与 `verifier_rules.json` 的 SHA-256（`sealed_manifests`），运行期任何封存文件改动都会把结果判为 `VOID`。

### 同预算盲跑与快慢漏斗
每次验证都让 agent 从未经修改的 `reference` 或 `baseline` 起步，隔离历史封存冠军源码。搜索期先用 `purpose="quick"`（多形状算子配 `anchor_cases` 与 `--auto-promote`）在几秒内筛掉编译和数值错误，并把 `PASS_FASTER` 候选自动零配额升格到 `score`。大改之前先用免费配对 `ablate`（4 对交替计时加 `DCE_SUSPECTED` 死代码检测）测出目标阶段的真实耗时占比。T2 搜索期用 3 对平衡窗口起步，只给少数 `NOISY` 或 `INCONCLUSIVE` 形状补跑配对。收官 `campaign_finish` 先剪掉拖慢耗时的改动块，再换全新随机种子和独立进程跑全量形状复测与进程内回放。

### 同场交替 ABBA 与不利基线对账
跨轮次（R1 对 R2）或跨方案对比一律放进同一会话跑四轮正反交替 ABBA，每次迭代前用至少两倍片上缓存大小的缓冲区清零冲刷 L2，以此抵消无锁频 GPU 的热漂移与顺序偏差。结果表固定报齐相对基线的几何平均加速比、相对最强零搜索基线（如 `torch.compile` 或公开前沿核）的净增益，以及最差单个形状的头对头比值。同时列明未缓存输入 Token、缓存命中率与 GPU 秒数，未获 `CONFIRMED` 的战役统一按 `1.000x` 回退基线计入总表。

### 轨迹对账与反汇编证伪
战役结束后用只读 `kernel-agent-rsi rsi audit-trajectory`（`mode=ro, query_only=ON`）扫描账本，不以写模式碰封存库。对 agent 上报的 `campaign_friction`，先核对 SQLite `campaign_submissions` 原始入参和耗时（`trace_verified=true`），筛掉记混参数的乌龙报案。对微架构直觉（例如“二维多波每波管一行就没有同步”或“换单周期超越函数必提速”），必须拉出编译产物的寄存器数、共享内存字节与 `ds_*`/`s_barrier` 指令计数，再配合同场单变量消融实测证伪。

### 按确定性海拔下沉修复
同一类摩擦或失误跨两场以上战役复发才立项改系统，并优先往高确定性层级落代码：
1. `tool_code`（接口防呆）：直接改工具契约消除多余往返和报错弃报，例如 `--auto-promote` 单轮升格、未知 `kind` 归入 `other` 永不拒收，以及命中已解摩擦当场返回 `[Agent Assist]`。
2. `guard`（搜索守卫）：在 `internal/search` 拦截结构性退化，例如 `StuckDetector` 捕获同哈希与 ABAB 震荡、分桶合成对 `.text` 去重并禁用精确形状表、按算力与带宽双顶计算理论下界。
3. `lint`（零 GPU 静态词法）：在 `crates/karsi-core/src/lint.rs` 拦截跨架构误写 PTX 或顶层 `tl.constexpr` 注解等必错代码，并补上历史误报的红绿回归用例。
4. `gate`（物理与统计判据）：在适配器与 `oracle.rs` 修正测量和数值边界，例如大张量 GPU 端 64-bit 双射折叠摘要、`reference_multi_cmd` 单进程批生成参考解，以及带近零 RMS 下界的 `|mean| > tol && |mean| > 5*SE` 偏置显著性检验。
5. `prose`（知识卡）：只有无法写成机械检查而不误杀合法内核的经验才写进 `kb/`，并且写明适用架构、编译器版本与失效反例条件。

## 知识防污染与容量淘汰

`skills/kernel-agent-rsi/SKILL.md` 只保留工具协议和通用搜索纪律，具体微架构参数全部收归 `kb/` 与 `hardware/*.json`，由 `campaign_next` 按锁定的 `arch` 动态检索下发，从根源上消除两份文档给出相反建议。离线提炼前执行提交前隔离，`NOT_CONFIRMED`、`VOID`、`CONTROL_ONLY`、`provisional` 与未过原始账本核验的记录一律剔除，防止错误结论进入下一轮合成。活跃经验池保持硬容量上限 $C=24$，满 $N_{\min}=20$ 次试验且净贡献 $\hat{c}(s) \le -0.10$ 的条目自动淘汰；任何增加常驻提示字节的改动都要过 `CheckCandidateEfficiencyGate`，拦截总 Token 膨胀而胜率不涨的退化。

## 解耦架构的正向防断链三查

单向下三角分层只能阻止下层反向导入上层，阻止不了上层切换入口后把下层晾成孤岛。每次冻结旧模块或新增 CLI 与 MCP 入口后，在合入前核对三件事：
1. 核对 SQLite 每张表在现役入口链路上是否既有写方又有读方，零读零写死表直接清理，只写不读表补齐消费端或删表。
2. 核对非冻结包的导出函数是否都有真实生产调用方，清理同义反复的占位评估桩与重复实现。
3. 核对所有 `<hint>` 与 `NextStep` 引导调用的工具名是否都在默认 `--tools campaign` 白名单内开放，并指向同一个 `<campaign-root>` 状态目录。

## 复盘沉淀分层化与 Lint 门禁（`KL01–KL08` / `RL01–RL07` / `C18`）

复盘产物不再靠人工自觉写规范，统一通过 `karsi-verify` 与 `kernel-agent-rsi` 机械校验：
- **KB 卡片 Lint（`kernel-agent-rsi lint kb kb/`）**：校验 `KL01–KL08`（身份/分类/状态、`arch` 或人工策展 `portable_scope: dsl_portable` 隔离、单场蒸馏严禁空架构、`>=15` 字符反例边界/代价否决、硬件/编译器因果机制、无密钥与降级词、溯源与 `<=12288` B 预算）。
- **复盘报告与数据包 Lint（`kernel-agent-rsi lint retro <file-or-dir>`）**：校验 `RL01–RL07`（无密钥/降级、显式证据边界、反推销词与离线禁止超前顶会主张、不利基线与代价指标、原始溯源锚点、五层 `guard > lint > gate > kb > prose` 归属与跨战役复发滞留 `prose` 必填 `why_not_higher_layer`、相对时间警告并豁免“最近邻”）。
- **五层确定性沉淀管线（`kernel-agent-rsi rsi retro --db <ledger> --format json|md`）**：只读汇总审计与摩擦聚类，对 `NOT_CONFIRMED`/未核验轨迹执行 VaG 隔离，按确定性海拔输出 `karsi-retro/v1` JSON 与 Markdown 并自过 `lint retro`；战役关闭时 `runCloseEpochRSI` 同步写入 `retro_state.json` 并由轨迹审计消费。
- **常驻门禁 `C18`（`scripts/real_boundary_audit.sh`）**：自动校验全量 `kb/` 卡片零错误、`SKILL.md` `<=6144` B 且不含特定微架构/ISA 字面量、`DefaultEnforcers()` 全部非 `prose` 规则均附带真实 `RegressionFixture`。
