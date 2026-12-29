# 实验全程自主化、微反例入链与存储索引统一收敛

状态：已交付　日期：2026-12-29　时间预算：2 个会话

## 问题

当前实验仍存三处半自动断点与存储多轨混杂：(1) 远端与多臂消融靠 `scratch/` 下 `karsi_remote*.py` 与手工脚本串联打包、独占锁启停与账本回传；(2) 新验证的形式化前置条件与微反例（7900 XTX 盲测 `S0` 检出 `18/20` 历史 `FAIL_CHECK`、`S1` 留出集 `0/12` 误杀冠军）游离在 `scratch/2026-12-29-formal-rsi-blindtest/`，未接入主漏斗与修错回执；(3) `.karsi/memory/` 被部分纳入 Git 并与 `hardware/profiles/`、`docs/kb-evidence.jsonl`、`verifier_rules.json` 及 `enforcers.json` 多路径回退并存，记录、记忆、索引与 Lint 存储缺乏单一真源。

## 目标

1. 在 `internal/store` 建立全仓唯一路径与 Schema 注册表，物理二分 Git 静态契约资产（`kb/`、`hardware/profiles/`、`hardware/policies/`、`docs/`）与 `.karsi/` 纯运行时目录（`campaigns.db`、`dataset/`、`memory/`、`contracts/`、`rsi/`、`index/`、`hardware/`），清退多路径猜测与 `.karsi/` 内 Git 跟踪残留。
2. 将算子形式化前置条件与微反例结构化收编为 `karsi-op-contract/v1`（`.karsi/contracts/<op>.json`），支持经 `internal/gateway` 自动提炼 `S0/S1` 反例并强制通过 `reference` 与历史冠军核零误报门禁后入库。
3. 在 `internal/funnel` 与 `internal/search` 接入微反例前置快筛（`T1-micro`）与白盒 `FAIL_CHECK` 诊断回执，毫秒级短路必错核并返回违反的前置条件 ID 与首个失败反例。
4. 合流在途 `fix/inflight-score-wall-grace` 与 `feat/dataset-and-benchmark`，在既有 `campaign run` 主链闭合“独占探针预检 → 多臂/多起点自主搜索 → 尾盘 `score` 保护与同进程终审 → 数据集增量入库 → 自动触发 `Dream`/规则演化与 `RL01–RL07` 复盘报告”全程无人值守闭环。
5. 在 `scripts/` 新增存储与索引拓扑机械门禁，拦截任何绕过 `internal/store` 路径注册表拼写持久化文件或向 `.karsi/` 引入 Git 跟踪文件的改动。

## 非目标

- 不删除或原地改写 `scratch/` 下的历史实验原始目录与离线证明脚本（归集与迁移对历史快照保持只读）。
- 不新增平行顶层 CLI 命令或平行实验驱动器，所有自治编排收敛在既有 `campaign`、`bench` 与 `rsi` 命令面内。
- 不在本规格内启动跨数小时的大规模 RLVR 权重微调训练。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：路径与 SQLite 收口于 `internal/store`，架构归一复用 `internal/verify`，倍数换算复用 `internal/memory`，子进程隔离与原子写复用 `internal/proc`，硬件与独占状态探针走 `internal/probe`，GPU/Profile 槽位锁与收据走 `internal/scheduler`，工具暴露走 `internal/tools`，微反例提炼唯一出站 HTTP 走 `internal/gateway`（思考常开）。
- 收敛配置字段或路径回退时，同步执行全仓子进程参数、文档、`README*` 与 `skills/` 命令字符串反扫，并通过 `TestDocumentedCommandsExist`、`TestSubcommandsRefuseForeignFlags` 与 `leak-check`（0 命中）。
- 兼容正在并行收尾的 `MISC/karsi-dataset-bench-wt` 与 `MISC/karsi-score-grace-wt`，待其测试通过后先行变基合入，不覆盖并行未提交改动。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| Git 静态资产与 `.karsi/` 运行时状态 100% 物理二分 | 根除 `.karsi/memory/` 半跟踪、硬件画像双份同名与 `enforcers`/`verifier_rules` 多处回退 | 维持 `.gitignore` 例外跟踪 `.karsi/memory/`：运行时擦写易污染工作区且与 `kb/` 职责重叠 |
| 微反例存为声明式 JSON 元数据 + 受控子进程确定性种子脚本 | 经 `internal/proc` 隔离超时强杀，防止越界核损坏主进程上下文且支持 SHA-256 跨进程复用 | 在控制面内嵌 Python 解释器或无隔离 `exec`：破坏零 CGO 边界且单个 OOB 核会拖垮整场评测 |
| 自治批跑复用既有 `campaign run` 生命周期钩子与 `scheduler` 锁 | 零平行栈即可打通独占预检、场间飞轮与数据集封存，消除 `karsi_remote*.py` 手工胶水 | 保留外部 Python 编排脚本调 SSH/CLI：绕过 `scheduler_jobs` 记账与 C12 主入口可达审计 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `store` 单一目录拓扑与路径收口 | P2 `contracts/` 微反例提炼与零误报门禁 | P3 `funnel` `T1-micro` 快筛与白盒回执 | P4 `campaign run` 全程自治与双分支合流 | P5 存储拓扑与写读闭环机械门禁 |
|---|---|---|---|---|---|
| 1 存储索引与 Lint 单一拓扑 | X | | | | |
| 2 微反例结构化提炼与门禁 | X | X | | | |
| 3 漏斗快筛与白盒修错回执 | X | X | X | | |
| 4 全程无人值守实验闭环 | X | X | X | X | |
| 5 存储与拓扑防回归门禁 | X | X | | | X |

## 验收标准

1. 当查询或写入任意记录、记忆、索引或 Lint 规则文件时，系统仅通过 `internal/store` 注册路径读写，写入后跨进程按真实查询条件可准确查到并读回一致内容（单位一致），且 `git ls-files .karsi` 输出为空。验证：真实 CLI 子进程读写回归测试与 `git ls-files .karsi` 检查。
2. 当为算子生成或更新 `.karsi/contracts/<op>.json` 时，系统经 `internal/gateway` 提炼前置条件与微反例，对 `reference` 及全部已知 `CONFIRMED` 冠军核验证误报率为 `0` 后落盘，并可跨进程按算子名与 SHA-256 命中读回。验证：子进程运行契约构建与历史 20 负例 + 18 冠军核回放测试。
3. 当提交含越界、漏掩码或原地改输入的缺陷核时，`T1-micro` 在全量 `T1/T2` 前毫秒级拦截，且 `campaign submit` 真实 CLI/MCP 子进程回执包含命中的微反例名与违反的前置条件 ID。验证：端到端 CLI/MCP 进程提交坏核与好核对照测试。
4. 当以单条 `campaign run` 命令运行多起点或多臂实验直至预算结束时，系统自动完成探针预检、尾盘在途 `score` 保护、终审 `audit`、`.karsi/dataset/` 源码与轨迹入库、`Dream`/规则门禁演化及 `lint retro` 通过的报告输出，全程零人工脚本介入。验证：端到端自治战役集成测试与真机单算子无人值守实跑。
5. 当在注册表外硬编码持久化 `.json`/`.jsonl`/`.db` 路径或向 `.karsi/` 添加跟踪文件时，门禁脚本当场报错拦截，且全仓检查全绿。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 合流 `score-grace` 与 `dataset-bench` worktree，清理已合入 worktree，完成 `store` 五域目录拓扑、`.karsi/memory` 迁出与多路径回退清零 | 1 |
| M2 | 落地 `.karsi/contracts/` 微反例 Schema、零误报门禁、`funnel` `T1-micro` 快筛与 `campaign submit` 白盒修错回执 | 2, 3 |
| M3 | 打通 `campaign run` 全程无人值守实验编排（独占钩子 + 收尾自动入库 + 自动飞轮 + `retro` 报告）与存储拓扑门禁 | 4, 5 |

## 待决定

- `.karsi/memory/` 现存 12 个 Git 跟踪文件处置：已定：将公开硬件与校准结论并入 `hardware/profiles/` 与 `kb/curated/`，把 `.karsi/` 改为 100% 纯运行时目录（不进 Git）。
- 微反例默认启用策略：已定：`campaign start/run` 对已登记或可从 `reference` 提取的算子默认开启 `T1-micro` 快筛与白盒回执（冠军核 0 误杀门禁把关）。
- 远端主机（`winHome` / `px-ts`）自治执行方式：已定：在远端装机部署同一 `kernel-agent-rsi` 二进制本机自治跑完，收尾由数据集同步命令只读拉回 `.karsi/dataset/` 增量，淘汰 `karsi_remote*.py` 逐步 SSH 代调。
- 在途两个 worktree（`fix/inflight-score-wall-grace` 与 `feat/dataset-and-benchmark`）合入顺序：已定：待其各自当前单测跑完后，先合入 `score-grace`、再合入 `dataset-bench`，并移除已合入 `main` 的 `MISC/karsi-exact-timing-wt`。
