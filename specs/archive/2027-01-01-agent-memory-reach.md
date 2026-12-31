# 代理能查到项目已有的记忆、硬件档案和知识卡

状态：已交付　日期：2027-01-01　时间预算：1 个会话

## 问题

在 `faf9488` 上以外部代理身份跑真实 MCP 会话（C 夹具两场战役，`gfx1100` 与 `xcore1020` 各一场模拟适配器战役），代理用不到下列已有内容：

1. `quick` 尝试只在账本里。变慢和算错的尝试在本场和下一场都查不到，`recall` 返回空；数据集 2,043 步里有 996 步是 `quick`。
2. `prior_experience` 的 `[AVOID …]` 行只有家族名，没有假设原文。
3. `xcore1020` 首屏的 4 张推荐卡全部写给 `xcore1500`，两张 `xcore1020` 实测卡没有出现。
4. `hw_get` 不带参数时忽略战役架构，返回全部档案 46,949 字符；带 `arch=xcore1500` 时返回 32,460 字符，`max_bytes` 默认 1,200 只管摘要，摘要又排不到悬崖结论。
5. `xcore1020` 没有公开硬件档案，实测上限只在 `scratch/` 里。
6. MCP `initialize` 没有 `instructions`，未装 skill 的代理不知道从哪一步开始。
7. 名为 `baseline` 的任务被当成算子名，误报同题卡，`kb_holdout_same_task` 也会按错误名字隔离。
8. 项目记忆的 32 条教训里有 5 条没有知识卡。
9. 首屏 `hardware_facts` 只按设备名找档案，战役只写了芯片名时缺实测上限（实现中发现）。

## 目标

1. `recall` 能按查询和按提交 ID 读到同一运行根内的历次尝试，`[AVOID …]` 行带假设原文。
2. 首屏优先给出本芯片实测的卡，`hw_get` 默认取战役架构并遵守 `max_bytes`，`xcore1020` 有带出处的公开档案。
3. 接入 MCP 的代理在握手时得到使用顺序，通用文件名不再当作算子名，5 条教训都有知识卡。

## 非目标

- 不把跨机数据集（`.karsi/dataset`）接进 `recall`，由用户另行决定。不改 `SchemaVersion`，不新增 CLI flag 和 MCP 工具名。不声称提速。

## 约束与必须保持的契约

- 遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角：账本查询在 `internal/store`（L0）与 `internal/search`（L3），工具接口在 `internal/tools`（L2），`internal/memory`（L0）不依赖上层。
- 同题留出、架构隔离、棘轮淘汰对尝试记录同样生效。尝试记录只读，不写 L2 记忆，不参与记分，未确认的提速标明未确认。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `recall` 直接读账本里的尝试 | 账本已有假设和结论，单一真源 | 给 `quick` 写 L2 记录：会进入 `ClosedIndex`、混合效应和 bandit 先验，改变搜索行为 |
| 固定槽位的卡写给别的芯片时让位给本芯片的卡 | 别的芯片的规格数字在本芯片上是错的 | 只调 BM25 权重：固定槽位先于检索，权重不起作用 |
| 档案超过 `max_bytes` 时只给摘要并写明完整大小 | 上限对整个回复有效 | 截断 JSON：代理无法解析 |

## 设计矩阵

| 目标 \ 设计参数 | P1 账本尝试检索 | P2 芯片优先与限长 | P3 握手说明、任务名与知识卡 |
|---|---|---|---|
| 1 尝试可查 | X | | |
| 2 芯片正确 | | X | |
| 3 入口与教训 | X | X | X |

## 验收标准

1. 当代理提交一次变慢和一次算错的 `quick` 后，系统在写入账本后按查询条件读回命中：`recall` 在本场和同根第二场返回这两次尝试的假设与结论，同题留出和不同架构时不返回。验证：`go test ./internal/search/... ./internal/tools/... ./cmd/kernel-agent-rsi/... -run 'Attempt|Recall|Avoid'`。
2. 当战役架构是 `xcore1020` 时，系统在首屏先列出 `xcore1020` 实测卡，`hw_get` 不带参数返回该芯片档案，回复不超过 `max_bytes`。验证：`go test ./internal/kb/... ./internal/tools/... ./internal/memory/...`。
3. 当客户端发送 `initialize` 时，系统返回 `instructions`，且其中点名的工具都在 `tools/list` 里；`baseline` 不再命中同题卡；教训矩阵 32 条全部有卡。验证：`go test ./internal/mcp/... ./internal/kb/...`。
4. 当运行全部门禁时，系统全部通过。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1 尝试检索与 `[AVOID …]` 假设 | 1 |
| M2 | P2 推荐卡、`hw_get`、`xcore1020` 档案 | 2 |
| M3 | P3 握手说明、任务名、知识卡、台账与归档 | 3、4 |

## 待决定

- 无
