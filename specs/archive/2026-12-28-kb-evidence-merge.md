# 知识库证据分级与多机经验统合

状态：已交付　日期：2026-12-28　时间预算：2 个会话

## 问题

75 张卡全标 `validated`，40 张 JSON 卡里只有 3 张带实验记录。盘点出 47 条多机经验（L4/A100/C600 30 条，winHome 17 条），其中 9 条与现有卡矛盾（如 `.cg` 阈值 32 vs 54 MiB、MLA Split-KV 开启阈值、C600 每 CTA 共享内存上限）。winHome 上 43 张蒸馏卡和 25 个 ratchet 反馈文件没有回流到项目。证据见 `scratch/2026-12-28-kb-hardening/`。

## 目标

1. 每张卡的 `status` 只取 `measured`、`measured_single`、`reference` 之一，并能追到入库的证据条目。
2. 9 条矛盾全部消解：卡片写明各自成立的条件，两边实测数都保留。
3. 有实测的新算子经验并入卡片，并带 `derived_from`，让同题隔离生效。
4. 引擎和评测方法类经验（降频豁免、预热、常驻进程隔离）进方法论文档，不进知识库。
5. 硬件配置文件与实测一致（gfx1100 L2 与 Infinity Cache，C600 每 CTA 共享内存）。

## 非目标

- 不批量导入 winHome 蒸馏卡，只吸收有确认成绩的条目。
- 不改 `playbook_bullets` 记忆系统，跨算子负迁移另立任务。
- 不做跨战役 ratchet 汇总，不改检索打分公式（证据档位降权见待决定）。
- 不更新共享包 `dist/aka-rsi-share-kit`。

## 约束与必须保持的契约

- 卡片 schema 仍是 `karsi-kb-card/v1`，`lint kb` 和 CI 的 C18 卡片检查保持全绿。`crates/karsi-core/src/lint/kb.rs` 的 `VALID_STATUSES` 同步支持 `measured`、`measured_single`、`reference`（保留旧枚举以兼容既有自测夹具）。
- 遵守 `docs/arch-contract.json` 的 L0→L4 分层：只改 `internal/kb` 和 `kb/`、`docs/`、`hardware/profiles/`；不动 SQLite 表结构（`internal/store`），也不动 GPU 调度（`internal/scheduler`）。
- `scratch/` 不进 git，所以证据摘要必须落在仓库内被跟踪的文件里。
- 同题隔离按 `derived_from` 和 `source_ref` 派生链工作（本日已修复）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 证据登记在 `docs/kb-evidence.jsonl`，每行一条实测 | 被 git 跟踪，可复核；放在 kb/ 外，不会被当成卡片加载 | 写进卡片正文：卡片变长，挤占提示词预算 |
| 档位由 Go 测试按证据条数核对 | 跨文件检查，单文件 Rust lint 做不了 | 只靠人工标注：会再次退化成全 `validated` |
| 矛盾按“适用条件”拆开写，不删一方 | 两边都是真机实测，差别在形状和工况 | 取最新一次：会丢掉另一种工况 |

## 设计矩阵

| 目标 \ 设计参数 | P1 证据登记与档位测试 | P2 矛盾消解 | P3 新经验入卡 | P4 方法论文档 | P5 硬件配置 |
|---|---|---|---|---|---|
| 1 档位可追溯 | X | | | | |
| 2 矛盾消解 | X | X | | | |
| 3 新经验入卡 | X | | X | | |
| 4 方法论分流 | | | | X | |
| 5 配置一致 | | | | | X |

## 验收标准

1. 当运行 `go test ./internal/kb/` 时，系统对每张 `measured` 卡核对至少 2 条登记证据（或至少 2 台机器），对 `measured_single` 至少 1 条，不满足就失败。验证：测试加一张缺证据的假卡，测试失败。
2. 当检索 9 个矛盾主题时，系统返回的卡写明两种成立条件和对应实测数。验证：逐条 `kb get`，与 `lessons-*.jsonl` 对照。
3. 当新卡写入后用 `kb search -arch gfx1100`（或对应架构）查其主题词时，系统在前 5 条命中并读回同一 `status` 与证据条数；其来源算子被设为同题隔离时不返回。验证：`SameTaskCards` 与 `SearchWithOptions` 单测逐张断言。
4. 当运行 `lint kb kb` 和 CI 卡片检查时，系统报 0 错。验证：本地运行 `make check`。
5. 当读取 `hardware/profiles/rx7900xtx-gfx1100.json` 和 `c600-xcore1500.json` 时，缓存和共享内存字段等于实测值。验证：与 `numeric/audit.md` 对照。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | 证据登记文件、三档状态、档位测试，现有 75 张卡重新定档 | 1、4 |
| M2 | 9 条矛盾改写，硬件配置修正 | 2、5 |
| M3 | 新算子经验入卡，方法论文档追加 | 3、4 |

## 待决定

- 无（已于 2026-12-28 全部拍板：`reference` 档检索得分乘 `0.85`；统合完成后在 `winHome` 补跑一轮同口径 `n=3` 有卡/无卡对照）。
