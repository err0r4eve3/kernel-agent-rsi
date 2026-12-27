# 全仓审查问题确认与修复（c805f33 + 当前工作区）

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

基于 `c805f33` 及当前 35 文件未提交工作区的审查（`scratch/2026-12-27-full-review/report.md`）确认：收尾复核写库失败仍会错误确认冠军、残缺 `paired.json` 可自定通过标准、多 case 冷测重复申报缓存清理、Oracle 报错被放行、`campaign_sweep` 不扣 GPU 预算、SSH 队列 PID 落错目录导致并发启动、缺失 token 账单被当零成本节省、独立试验按文件名合并为修复链，以及若干 P2（rocm-smi CSV、Python 缩进哈希、Eagle 池空间校验、经验截断归因、disabled 记忆回落默认库、T2 物理否决未重算聚合与报告、C600 样本切片清理计数、通信重叠并集、关闭后墙钟仍增长）。

## 目标

1. 在 `L0` 收紧源码哈希、rocm-smi CSV 探针、禁用记忆库拒开与 SQLite 账本计量/封存/墙钟冻结原语。
2. 在 `L1` 修复多 case 冷测清理、SSH 队列 PID 与前台切目录、Eagle 加载空间校验、复核写库错误透传、T2 物理否决重算、谱系链隔离、token 缺账拦截与通信交集并集。
3. 在 `L3` 收尾强制以冻结计划与已落库 `close-gate` 正向通过为准、为 `campaign_sweep` 接通 GPU 计量/中途预算复查/首轮截止时间与 Oracle 严格拒错、对齐经验召回预算与归因，并隔离 MCP disabled 记忆库。
4. 在 `L4` 统一 CLI 与 MCP 启动对 disabled 记忆库的隔离语义，修复 C600 适配器切片与清理计数一致性，并完成真实子进程与全量门禁验证。

## 非目标

- 不修改 SQLite Schema（保持 Schema 14 不变）。
- 不新增 CLI Flag（守卫 `<= 320`），不新增 MCP 工具（保持 `<= 22`）。
- 不回退或丢弃当前工作区已有的 35 文件未提交修复（保留第 13、15、16 项与第 11 项部分修复）。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角分层：调度收据复用 `internal/scheduler`、工具定义复用 `internal/tools`、子进程隔离与原子写复用 `internal/proc`；避免零调用导出。
- 保持 `CGO_ENABLED=0`、`A1–A9` 与 `C1–C18`，文档与技能命令字符串零漂移；`scratch/` 保持未跟踪且不入库。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| sweep GPU 计量复用 `scheduler_jobs` 专用槽位 `sweep-gpu-meter` | 零 Schema 变更即可被 `GetCampaignUsage` 累加且不被 `gc` 误删 | 新增 SQLite 计量表：违反保持 Schema 14 约束 |
| 收尾以 `LatestCloseGateClaim` 正向持久化且 `SealFiles` 成功为准 | 阻止 `reviews` 写库失败或封存失败时误签冠军 | 仅查 `RejectedClaim` 无否决行：写失败会静默放行 |
| `memory.Open` 拒绝 disabled 哨兵词，MCP/CLI 不回落默认库 | 根治误建 `./disabled` 及误写 `.karsi/memory` | 仅在调用方加 `if`：容易漏掉新入口 |
| 经验召回预算统一为 `1200B`，避免中段裁剪误归因 | 确保发出的条目与 `recalledSessionRefs` 一一对应 | 保持 `2400B` 后中段裁剪：会给不可见条目计分 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 原语与账本计量 | P2 `L1` 执行/漏斗/归因门禁 | P3 `L3` 战役确认/扫描/MCP 隔离 | P4 `L4` CLI/适配器与端到端门禁 |
|---|---|---|---|---|
| 1 `L0` 原语与账本计量 | X | | | |
| 2 `L1` 执行、漏斗与归因门禁 | X | X | | |
| 3 `L3` 战役确认、扫描与 MCP | X | X | X | |
| 4 `L4` CLI、适配器与验证 | X | X | X | X |

## 验收标准

1. 当 `CanonicalCodeHash`、rocm-smi CSV、`memory.Open("disabled")` 与 `store` 账本计量/冻结被调用时，缩进与字符串字面量哈希分离、`card0,99` 解析为 99%、disabled 拒开、sweep 写入的 GPU 毫秒可经 `GetCampaignUsage` 读回且已关闭战役墙钟读回恒定。验证：`CGO_ENABLED=0 go test ./internal/patch ./internal/probe ./internal/memory ./internal/store`。
2. 当多 case 冷测、SSH 队列、Eagle 加载、ReviewClaim 写失败、T2 物理否决、独立试验归因、缺失 token 门禁与重叠通信计算运行时，清理次数真实对应、SSH 不并发启动、错配 DNA 被跳过、写失败报错返回、物理否决同步更新聚合/UQ/Markdown、独立试验不合并且可重建、缺账禁止晋级、通信重叠按并集计算。验证：`CGO_ENABLED=0 go test ./internal/adapter ./internal/runner ./internal/queue ./internal/evo ./internal/campaign ./internal/funnel ./internal/datarsi ./internal/harness ./internal/profiler`。
3. 当战役收尾缺文件/夸大收益/残缺 `paired.json`/写库或封存失败、sweep 缺失 Oracle/超 GPU 预算/首轮超时、召回接近 1200B、MCP 处于 disabled 记忆模式时，系统拒签冠军、如实计量并中断调度、只归因可见完整经验且 `hw_record` 拒绝写入默认库。验证：`CGO_ENABLED=0 go test ./internal/search ./internal/mcp`。
4. 当真实 CLI/MCP 子进程执行 disabled 记忆隔离与 C600 适配器样本切片时，不创建 `./disabled` 也不污染 `.karsi/memory`，切片清理计数与逐样本证据一致，且全量门禁与原复现脚本通过。验证：`make build && make test && make test-race && make check && sh scratch/2026-12-27-full-review/fault.sh && sh scratch/2026-12-27-full-review/queue.sh`。

## 待决定

- 已定：用户要求按审查报告确认并修复全部问题，均按推荐默认值执行。
