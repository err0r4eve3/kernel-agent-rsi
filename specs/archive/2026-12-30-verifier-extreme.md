# 静态四域抽象解释与动态联合区间验证器极致升级及跨仓泛化盲测

状态：已交付　日期：2026-12-30　时间预算：1 个会话

## 问题

当前静态符号验证器在 345 对三厂商真实修复 PR 无 Schema 差分基准上检出 `44/345`（`12.8%`），`dev` 分片漏检集中于缺失 `@triton.jit`、跨语句 SSA 32 位偏移溢出、LDS/SMEM 容量与跨 Wave 栅栏缺失、低精度归约及宿主默认流契约；动态 `karsi_certified_check.py` 尚未合入逐步 $L_2$ 根均方舍入传播、全域标准化残差判据与转置/尾块对抗视图，且缺少未接触新仓库的预注册分布外（OOD）泛化盲测。

## 目标

1. 在 `crates/karsi-core` 实现四域通用抽象解释（`KP49`–`KP52`），将 345 对 PR 静态差分检出提升至 `>= 85/345`，保持 143 核基准真误报 `0/87`、345 对修复后核新增 Error `0/345`、单核均耗 `< 2.0 ms`。
2. 在 `examples/_shared/karsi_certified_check.py` 合入逐步算子 $L_2$ 根均方舍入噪声、全域均方标准化残差与系统偏置联合判据、OOM 回退 CPU 及内外步长 `NaN` 间隙与素数尾块对抗视图，在 96 个留出算子上保持误报 `0/488` 并降低坏核逃逸率，热缓存判定 `< 1.0 ms`。
3. 保持 `docs/arch-contract.json` 定义的 `L0→L4` 分层与 `internal/verify`、`internal/funnel` 调用契约双向兼容，不修改 `internal/store` 的 SQLite Schema。
4. 先冻结验证器代码 SHA-256 预注册，再从独立宽松许可开源仓库采集 `>= 120` 对未见修复 PR 落盘 `testdata/verifier_ood_corpus/`，完成跨新仓盲测、`merged_at` 时间切分检验与单变量消融。

## 非目标

- 不针对特定仓库名、PR 编号、作者标识或测试形状字典编写特例匹配规则。
- 不在零执行纯静态阶段强行判定无参考规格的算子专属数学公式系数对错（此类归入动态层检验）。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖；所有架构识别继续归口 `internal/verify`，子进程执行继续归口 `internal/proc`。
- 静态规则开发仅允许读取 `testdata/verifier_pr_corpus/` 的 `dev` 分片（170 对），严禁读取 `holdout`（175 对）源码调规则；新 OOD 语料须在验证器 SHA-256 锁定后采集并一次性盲测，全部入库文件须为 MIT / Apache-2.0 / BSD 许可且过原生 `leak-check` 0 命中。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 用函数内 SSA 位宽格、表达式支配保护、LDS 符号容量与 CFG 栅栏四域抽象解释替代单行正则 | 跨语句追踪 `int32` 派生偏移、局部 `-inf` 掩码支配与片上容量，修复后自然消警且零误报 | 继续堆叠特定变量名正则：换变量名即漏检，且在跨仓库盲测时过拟合坍塌 |
| 动态层采用逐步 $L_2$ 舍入上界 + 全域标准化残差均方/偏置双门限 + 内外步长 `NaN` 间隙视图 | 解决正负抵消时 `abs(y)` 塌缩导致的误报，同时识破卡在单点极值边界内的整张量截断与内层步长漏乘 | 单纯调小全局容差倍数 `k`：在长累加合法重排算子上直接引发假阳性误报 |
| 冻结验证器 SHA-256 后采集未见新仓 PR 并做 `merged_at` 时间切分盲测 | 既有 `holdout` 与 `level3` 已在前期报告观测过总分，仅靠旧集重测不足以排除隐式选择偏差 | 只在现有 345 对 PR 上复测：缺少跨仓库与跨时间分布外独立证据 |

## 设计矩阵

| 目标 \ 设计参数 | P1 Rust 四域静态抽象解释 | P2 动态 $L_2+Z^2$ 区间与对抗视图 | P3 `internal/verify` 契约集成 | P4 预注册跨仓 OOD 盲测与消融 |
|---|---|---|---|---|
| 1 静态四域检出翻倍且零新增 Error | X | | | |
| 2 动态区间与对抗视图压降逃逸率 | | X | | |
| 3 `L0→L4` 控制面验证契约无损接通 | X | | X | |
| 4 跨新仓/时间切分 OOD 泛化盲测与消融 | X | X | X | X |

## 验收标准

1. 当对 `testdata/verifier_pr_corpus/` 全部 690 个前后核快照与 143 个真实算子运行 `cargo test` 时，系统差分检出 `>= 85/345`、修复后新增 Error 为 `0/345`、143 核真误报为 `0/87` 且单核均耗 `< 2.0 ms`。验证：`cargo test --manifest-path crates/karsi-core/Cargo.toml --release -- --nocapture`。
2. 当对动态认证区间套件与留出算子集运行测试时，系统保持好核误报 `0/488`、坏核检出高于 `v3`（`> 888/950`）、内层/外层步长 `NaN` 间隙与尾块对抗视图准确拦截步长漏乘且缓存热判定 `< 1.0 ms`。验证：`python3 -m unittest discover -s examples/_shared -p 'test_*.py'` 与留出集评测脚本。
3. 当运行全仓架构、真边界与竞态测试门禁时，系统 `L0→L4` 依赖、Go↔Rust `internal/verify` IPC 契约与 `leak-check` 全部零违规通过。验证：`make test && make test-race && make check`。
4. 当以预注册锁定的验证器二进制对新采集写入 `testdata/verifier_ood_corpus/` 的 `>= 120` 对独立未见仓库 PR 语料由跨进程测试按 `manifest.json` 读回一致并执行一次性盲测与单变量消融时，系统输出完整 `dev`/`holdout`/`unseen_ood`/时间切分检出率、95% CI、双侧 Fisher `p` 值且修复后新增 Error `<= 1%`，报告通过诚实审计。验证：`cargo test --test ood_corpus` 与 `python3 ~/.claude/scripts/research-report-audit.py`。

## 待决定

- 无（按用户指令直接推进实现与盲测交付）。
