# Harness RSI 主干闭环、弱模型自治防呆与主入口防脱节门禁

状态：已交付　日期：2026-12-25　时间预算：1 个会话（估计 2 小时）

## 问题

现有 `arch_lint.sh` 与 `real_boundary_audit.sh` 仅检查全仓是否存在任意调用方，导致侧车命令 `cmd_rsi.go` 充当伪见证，掩盖了主战役链路的五处脱节：`evolve-harness` 演进的 `SurfaceSpec` 未被 `campaign run` 读取且回退到标题子串自证；`CurateOnline` 写 `campaignID` 作用域而 `RecallForMode` 读 `global` 致跨战役断流；弱模型漏填 `evidence_refs` 使归因棘轮空转；`StuckDetector` 仅记摩擦不熔断；`CampaignService` 收官未自动沉淀经验且未接入 `verifier_rules.json`。

## 目标

1. 打通跨战役 `global` 经验作用域、MCP 会话级隐式+显式白盒归因与 `CampaignService` 收官自动 Epoch 沉淀（正向限 `CONFIRMED`，硬错独立入反策略轨）。
2. 扩展 `MineRuleCandidates` 源码模式挖掘，并在 `CampaignService` 启动封存与提交预检中强制接入 `verifier_rules.json` 零 GPU 拦截。
3. 将 `StuckDetector` 升级为零配额主动防震荡熔断（拒收重复/ABAB 哈希并自动切换推荐父代），并在 `SubmissionReply` 按瓶颈动态补推微知识卡摘要。
4. 统一 `SurfaceSpec` 与 `campaign run` 真实生效提示/策略文件，消除标题子串自证并接入命令级弱模型沙盒回放门禁（`--eval-cmd`）。
5. 在 `ast_boundary_check.go` 与 `real_boundary_audit.sh` 新增主战役入口可达性与分区闭合门禁 `C12`，在历史真实脱节坏样例上必败。

## 非目标

- 在战役运行中途热修改已封存的 `verifier_rules.json` 或常驻系统提示词。
- 恢复已删除的 `internal/orchestrate` 内置慢模型代码生成循环。

## 约束与必须保持的契约

- 严格遵循 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：SQLite 读写归属 `internal/store`，工具面归属 `internal/tools` 与 `internal/mcp`，子进程隔离归属 `internal/proc`，出站 LLM 网关归属 `internal/gateway`，资源队列排他锁归属 `internal/scheduler`，环境探针归属 `internal/probe`。
- 保持 `CGO_ENABLED=0` 静态编译、零 Python 控制面与 `$HOME` 外沙盒隔离契约。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `CurateOnline` 同步将带架构标签的经验晋升至 `global` 并在新战役自动 `WarmStart` | 消除写 `campaignID` 读 `global` 的分区键错位，同时保留 `StrictHardwareVeto` 跨卡隔离 | 取消作用域全表混读：会导致无架构标签的局部噪音跨战役污染 |
| `campaign run` 直接从 `LiveDir`（回退内置默认）加载 `SurfaceSpec` 提示模板与 `hint_policy.json` | 让 `evolve-harness` 的每一处晋级 1:1 改变真实弱模型会话行为 | 保留硬编码 `l.prompt()` 另做同步脚本：双源维护必再次漂移脱节 |
| 新增 `C12` 以 `CampaignService` + `cmdCampaignRun` 为根做 AST 调用图与表面文件可达性校验 | 阻断 `cmd_rsi.go` 侧车命令充当伪调用方掩盖主链路悬空的根因 | 继续在 `C3/C11` 手工追加函数名 grep：只能事后堵单点，挡不住新孤岛 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `datarsi/store` 作用域合一与会话自动归因 | P2 `harness` 规则挖掘与 T0 `verifier_rules.json` 封存接入 | P3 `search` 零配额防震荡熔断、微卡补推与收官 Epoch 沉淀 | P4 `SurfaceSpec` 真表面绑定与 `--eval-cmd` 沙盒门禁 | P5 `C12` 主入口可达性 AST 门禁与历史坏样例自测 |
|---|---|---|---|---|---|
| 1 跨战役经验合一与自动归因 | X | | | | |
| 2 源码规则挖掘与 T0 封存接入 | X | X | | | |
| 3 防震荡熔断、微卡补推与收官沉淀 | X | X | X | | |
| 4 真表面绑定与弱模型沙盒门禁 | X | X | X | X | |
| 5 主入口防脱节 AST 门禁与自测 | X | X | X | X | X |

## 验收标准

1. 当战役 1 获 `CONFIRMED` 收官并在同库同 `arch` 启动战役 2 时，系统自动完成 Epoch 沉淀并在战役 2 的 `campaign_next` 中返回战役 1 的快慢对或策略条目；当弱模型读取 `kb_get` 或收到活跃条目后提交终态结果（未手填 `evidence_refs`）时，对应条目的 `helpful/harmful` 计数自动更新。验证：`go test ./internal/datarsi/... ./internal/search/...`。
2. 当 `<KARSI_ROOT>/rsi/verifier_rules.json` 存在经零误报语料门禁晋级的声明式规则时，`campaign_start` 将其纳入封存清单且 `campaign_submit` 在零 GPU T0 阶段拦截命中规则的源码。验证：`go test ./internal/harness/... ./internal/search/...`。
3. 当弱模型连续提交相同非可重试源码哈希或触发 `ABAB` 震荡时，`campaign_submit` 零配额拒绝推进重复评测并在回执中给出逃逸父代与熔断提示（同时保留摩擦落库）。验证：`go test ./internal/search/... ./cmd/kernel-agent-rsi/...`。
4. 当 `rsi evolve-harness` 晋级新表面文件到 `LiveDir` 时，`campaign run` 读取该表面渲染启动提示；当移除标题子串自证并使用真实核语料或 `--eval-cmd` 沙盒脚本评测时，空洞标题注入候选被门禁拒绝。验证：`go test ./internal/harness/... ./cmd/kernel-agent-rsi/...`。
5. 当在复现今日三类真实脱节（`SurfaceSpec` 文件主入口未读、在线沉淀仅侧车 CLI 调用、标题子串自证）的坏夹具上运行 `./scripts/real_boundary_audit.sh --selftest` 时，`C12` 全部报错拦截，且现役仓库 `make check` 零报错通过。验证：`./scripts/real_boundary_audit.sh --selftest && make check`。

## 待决定

- 弱模型验证与盲审模型：已定：使用已在双端 prehook 放行的 `Gemini Helium (Medium)`。
- 并行工作区隔离方式：已定：在独立 `git worktree` 实现、全量验证并推送，不触碰主工作树未提交改动。
