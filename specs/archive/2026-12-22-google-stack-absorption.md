# 吸收 Google 算子与 Agent 技术栈架构升级

状态：已交付　日期：2026-12-22　时间预算：4 个会话

## 问题

对照 Google 7 个开源项目调研（见 `scratch/2026-12-22-google-stack-survey/report.md`），`kernel-agent-rsi` 存在 4 处短板：MAP-Elites 仅字典序轮询选父且调参器硬截断 256 点、把类别线性编码为 IDW（`internal/search/archive.go`、`autotune.go`）；战役协议与候选同区且缺独立对抗审稿与动态 Headroom 停机；RSI 仅拼 L1 笔记并用 BM25 字符串包含做门禁（`internal/rsi/dream.go`、`gate.go`）；LLM 凭据经环境变量直传子进程，缺网关隔离与挂起/分叉运行时。

## 目标

1. 落地统一纯 Go SQLite 协调底座（`internal/store`）：`WAL + STRICT + FK + FTS5` 承载战役/搜索图/萤火虫池/经验库/密封清单。
2. 落地二次蒸馏进化与黑盒调参引擎（`internal/evo`）：条件 DNA、Eagle Strategy + 标量化、FunSearch 签名聚类/简洁度/退火/岛重置/递增 few-shot、Beam 退化门禁/分叉、老化淘汰、双速 Cascade。
3. 补齐受保护战役状态与独立审稿：协议清单密封、自动停机（`TargetMet/Plateau/MaxRounds`）、只读对抗审稿（重算原始收据审 `claim/stop`）、动态 Roofline Headroom 账本。
4. 升级 RSI 为 Harness² 表面自进化与 AX 环回 `karsi-gateway` 凭据隔离及 `suspend/resume/branch` 运行时。

## 非目标

- 引入 Python 运行时依赖或 CGO（维持 `CGO_ENABLED=0` 静态单二进制）。
- 搭建 Kubernetes、Agent Substrate 或 PostgreSQL 分布式控制面。
- 重写 `karsi-verify` 的 7 态判决引擎与 ABBA/BAAB 配对统计核心。
- 修改并行代理正在进行的 30 个未提交修复文件（`specs/2026-12-22-review-fixes-and-real-data.md`）。

## 约束与必须保持的契约

- 保持零 Python 与 `CGO_ENABLED=0` 静态构建；引入纯 Go SQLite（`modernc.org/sqlite`）统一状态与检索存储。
- `karsi-ipc/v1` 黄金向量与 `make build && make test && make check` 全绿（读自 `Makefile`、`testdata/golden_vectors.json`）。
- 兼容现有 `optimize-config.slow-llm.json` 与 `karsi-relay` CLI 契约（读自 `docs/relay.md`、`examples/flash_mla_playbook/`）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 纯 Go SQLite（`modernc.org/sqlite`，WAL+STRICT+FK+FTS5） | 关系事务、多表联查、FTS5 检索一步到位且保持 `CGO_ENABLED=0` | 手写 JSONL+`flock`+自研 BM25：多表联查与并发事务开发维护量过高；CGO SQLite：破坏静态交叉编译 |
| 磁盘密封大件 + SQLite 元数据双层结构 | 沿用 TPU Agent Suite `hc/` 模式，避免二进制/大 trace 膨胀 DB | 全量塞入 SQLite BLOB：备份慢、易锁膨胀 |
| 独立新包增量合入（先 `store + evo`） | 与并行代理 30 个在改文件零冲突，先过单测与 `-race` | 直接改 `internal/search/`：与并行代理冲突 |
| 纯 Go 环回 `karsi-gateway` 注入凭据 | 标准库切断子进程读 env 泄漏与越权外联 | 仅靠环境变量传 Key：被测脚本或工具可读取 env 泄漏 |

## 验收标准

1. 当 `internal/store` 打开 DB 并写入战役、搜索节点、萤火虫池、密封清单与经验条目时，系统启用 WAL/STRICT/FK、检出被篡改的密封文件、通过 FTS5 召回经验并在并发写 `-race` 下零错误。验证：`go test -race ./internal/store/...`。
2. 当在含条件分支与混合类型的大参数空间（>500 组合）运行 `evo.EagleOptimizer` 时，系统通过 DNA 编码与吸引/排斥收敛到可行最优、避开不可行区并支持 SQLite 持久化重载。验证：`go test -race ./internal/evo/... -run TestEagle`。
3. 当多岛进化运行超过重置周期或出现退化分支时，系统按签名聚类与简洁度退火采样、触发岛重置、拦截未达 `keep_factor` 的 Beam 节点、支持任意节点分叉及双速 Cascade 切换。验证：`go test -race ./internal/evo/... -run TestFunSearch\|TestMaxKernel`。
4. 当受保护战役脚本被篡改或调用只读审稿 `claim/stop` 时，系统拒绝清单不匹配的脚本并重算原始收据给出结论或最多 3 条报价续跑方案。验证：`go test ./internal/campaign/... ./internal/review/...`。
5. 当 `rsi` 提出超配额 always-on 改动或含 grader 泄漏的候选表面时，系统在静态校验拦截；合规改动经 Propose–Probe–Compose 匿名含基线对照通过后才可 `apply`。验证：`go test ./internal/harness/...`。
6. 当启用 `karsi-gateway` 运行子进程时，环境仅含占位符密钥、真实密钥由环回网关注入且非白名单域名被拒，并支持 `suspend/resume/branch`。验证：`go test ./internal/gateway/...`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 增量 1：`internal/store`（SQLite 底座）+ `internal/evo`（进化与调参引擎） | 1–3 |
| M2 | 增量 2：`internal/campaign`（密封战役+审稿+Headroom）+ `internal/harness` + `internal/gateway` | 4–6 |
| M3 | 增量 3：待并行代理合入后接线 `cmd/`、`internal/search/orchestrator.go` | 1–6 |

## 待决定

- 实施顺序按增量 1→2→3 推进：按默认值执行（先落零冲突独立包 `store + evo`）。
- 暂停触碰并行代理 30 个在改文件直至合入 `main`：按默认值执行。
- 状态存储技术选型：已定：采用纯 Go SQLite（`modernc.org/sqlite`）+ 磁盘密封大件。
- 双速 Cascade 默认升级阈值：按默认值执行（`plateau_turns=3`）。
