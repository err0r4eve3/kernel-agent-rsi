# 字段统一与代理工具接通

状态：已交付　日期：2026-12-27　时间预算：1 个会话

## 问题

两轮只读审查发现同一个量在各层写法不同：硬件名有四套分类，延迟降幅与倍数混用，慢快对的机制族写进瓶颈列。代理工具各自读默认目录，看不到所服务战役的记忆、知识库、硬件规格与规则。原子写和文件锁有二十余份副本，其中五份共用固定临时文件名。

## 目标

1. `L0` 各留一份实现：`internal/verify` 判硬件名，`internal/proc` 写文件与加锁，`internal/memory` 换算倍数。
2. `internal/store` 升到 schema 14：`slow_fast_pairs.family` 单独存机制族，旧行从同一编辑的轨迹回填。
3. `L1/L3` 的 MCP 工具与 `campaign_submit` 用同一份战役设置：记忆、知识库、`arch_spec`、检查规则、保护模式、参数格式。
4. `L4` 子命令只接受它读取的 flag，文档与提示中的命令都能在真实 CLI 上运行。

## 非目标

- 不改评测判定阈值、计时协议与封存账本内容。
- 不增加 MCP 工具，不放宽 flag 总数 320 的上限。

## 约束与必须保持的契约

- 遵循 `docs/arch-contract.json` 与 `L0→L4` 下三角依赖；规范包为 `internal/proc`、`internal/store`、`internal/probe`、`internal/tools`、`internal/gateway`、`internal/scheduler`。
- schema 13 及更早的账本保持只读可查；写模式打开时才迁移，且可重复执行。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 机制族单独成列，查询同时匹配族与瓶颈 | 旧行仍可命中，新行两个维度都可查 | 只改写入端：旧账本里的族名会失配 |
| 历史 `speedup_pct` 保持原值 | 字段本来就是延迟降幅，错的是显示端换算 | 迁移时改数值：封存证据会变 |
| `mcp` 用位置参数接收战役 ID | flag 总数已到上限，两个活动战役也能分清 | 新增 `--campaign`：超出 flag 上限 |
| `arch_lint` 增加 `A9` | 新的锁或原子写副本在检查时就失败 | 只写文字约定：副本已经出现二十余次 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `L0` 单一实现 | P2 schema 14 | P3 `L1/L3` 战役作用域 | P4 `L4` CLI 与文档 |
|---|---|---|---|---|
| 1 单一实现 | X | | | |
| 2 机制族成列 | X | X | | |
| 3 工具接通 | X | X | X | |
| 4 命令一致 | X | | X | X |

## 验收标准

1. 当同一芯片以不同名字出现时，分类结果相同；当并行进程写同一文件时，文件内容完整。验证：`go test ./internal/verify ./internal/proc ./internal/memory`。
2. 当以写模式打开 schema 13 账本时，慢快对得到机制族；当只读打开时，查询仍返回结果。验证：`go test ./internal/store -run Schema14`。
3. 当战役使用自定义目录与规则且另有活动战役时，每个代理工具都按所服务的战役作答，`recall` 能查到另一进程刚写入的提交。验证：`go test ./cmd/kernel-agent-rsi -run 'AgentTools|SpentBudget'`。
4. 当文档、技能、知识卡或程序提示写出一条命令时，真实 CLI 具备该子命令与 flag。验证：`go test ./cmd/kernel-agent-rsi -run 'DocumentedCommands|ShadowCampaignCommands'`。
5. 当运行全部门禁时，零失败退出。验证：`make test && make test-race && make check`。

## 待决定

- 已定：按推荐方案执行，迁移随首次写模式打开自动进行。
