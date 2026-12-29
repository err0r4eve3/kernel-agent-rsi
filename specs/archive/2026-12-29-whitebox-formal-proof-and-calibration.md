# 白盒形式化证明、轨迹模型检验与双卡物理公理校对

状态：已交付　日期：2026-12-29　时间预算：1 个会话

## 问题

现有白盒校验器只对有限采样点与标签文本做比对，存在 4 处盲区：`OCC-CODE` 未覆盖 `t=0`、`r=0`、`t>T_max` 与部分上界模式；`T2-CODE` 漏掉 `n<min_pairs`、跨轮反号和 Bonferroni 分支；`BOUND-LABELS` 未校对触发谓词；过程层状态转移零机检。此外 `oracle.rs` 仅按拷贝带宽算下界，会在纯读/纯写带宽更高的架构（如 C600）把合法只读核误判为 `SUSPICIOUS_TOO_FAST`。

## 目标

1. 在 `crates/karsi-core`、`internal/verify`、`internal/memory` 与 `internal/funnel` 落地分方向物理下界 `T_lb` 及显式 `threads_per_block=0` 零驻留语义。
2. 在 `crates/karsi-core`、`internal/campaign`、`internal/search` 与 `internal/rsi` 内置形式化代数属性测试、`karsi-verify selftest` 断言及规则执行者登记。
3. 基于本机 `z3` 建立全域 SMT 等价与性质证明器，对齐 `formalization.md` 全域公式并接入瓶颈分类真实代码比对与 100% 变异自检。
4. 对照 `internal/store` 只读账本契约，对全仓去重后 43 场真实 SQLite 账本（439 步）执行 POMDP 状态转移与预算守恒轨迹模型检验（Trace Check）。
5. 在 `winHome`（RX 7900 XTX）与 `px-ts`（MetaX N260 MACA）运行零 Token 原生微核基准，实测核验驻留阶跃与分方向带宽下界公理。

## 非目标

- 不跑消耗 LLM Token 的长程战役 A/B，也不改变战役墙钟截止预算契约。
- 不修改 `internal/store` 的 SQLite Schema（`SchemaVersion` 不变），不新增 CLI 子命令、flag 或顶层 MCP 工具。
- 不把历史回放或启发式规则 `M1–M5` 包装成确定性因果收益定理。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：Go↔Rust IPC 结构体字段保持双向一一对应（C17），`internal/*` 零孤儿导出（C9），子进程与原子写维持 `internal/proc` 边界，不触碰 `internal/gateway` 与 `internal/scheduler`。
- 仓库跟踪范围严守 `Makefile` 的 `check-py-scope`（不在 `PY_ADAPTER_DIRS` 外新增被 Git 跟踪或未忽略的 `.py` 文件）；一次性证明与微核脚本落入 `scratch/2026-12-28-operator-whitebox-research/`。
- 全仓 50 份历史 `.db` 账本保持严格只读（拷贝至临时目录检验，检验前后原文件 SHA-256 零变化）；现有 `golden_test.go` 与缺省只填 `copy_bandwidth_gbps` 的画像保持 100% 向后兼容。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 扩展既有 `ArchSpec` 与 `byte_floor` 可选方向字段 | 零新增 IPC opcode，兼容旧画像且直接消除 C600/N260 只读核过快误判 | 新增独立 IPC opcode：增加双端样板代码且旧调用点仍会误判 |
| 双轨验证：仓内 Rust/Go 属性守卫 + `scratch/` Z3 SMT 证明 | 仓内测试随 `make test`/`make check` 常驻防回归，Z3 提供全域 `UNSAT` 数学证明 | 只写 `scratch/` Python 脚本：不进 `make check`，后续改代码会静默漂移 |
| 区分 `threads_per_block: Some(0)`（零驻留）与 `None`（缺失维度） | 消除 0 线程块返回正驻留的数学矛盾，同时保留 NCU 部分采集的上界报告 | 把 `None` 也判 0：破坏部分采集模式 `partial_upper_bound` 既有契约 |
| 真机用原生 HIP/Triton 与 MACA `mxcc` 微核实测物理公理 | 纯数学无法证明硬件行为，双架构微核 2 分钟零 Token 即可给出物理实证 | 只靠数据手册推演：无法检验半双工读写反转、LDS 半池与实测底噪 |

## 设计矩阵

| 目标 \ 设计参数 | P1 分方向下界与驻留域 | P2 仓内属性与执行者 | P3 Z3 证明与规范对齐 | P4 全仓账本轨迹检验 | P5 双卡真机微核校对 |
|---|---|---|---|---|---|
| 1 分方向下界与驻留语义 | X | | | | |
| 2 仓内属性守卫与执行者 | X | X | | | |
| 3 Z3 全域证明与规范对齐 | X | X | X | | |
| 4 全仓 43 场轨迹模型检验 | | X | X | X | |
| 5 双卡物理公理微核实测 | X | | X | | X |

## 验收标准

1. 当画像或用例给出 `pure_read_bandwidth_gbps` / `pure_write_bandwidth_gbps` 或读写字节拆分，或传入 `threads_per_block=0` 时，系统按分方向下界放行 C600 合法只读/只写核、拦截超限快核，并对 0 线程块返回 `resident_ctas_per_cu=0`（`None` 仍报部分上界）。验证：`cargo test --workspace && go test ./internal/verify ./internal/memory ./internal/funnel`。
2. 当执行仓内自检与规则执行者测试时，系统对驻留、`T2` 9 级判决、分方向下界、瓶颈优先级格及账本时间预留运行随机属性断言并通过 `DefaultEnforcers()` 回归夹具检查。验证：`./target/release/karsi-verify selftest && go test ./internal/campaign ./internal/search ./internal/rsi`。
3. 当运行 Z3 证明器与形式化校验器时，全部 SMT 等价/性质定理返回 `UNSAT`（零反例），代码比对覆盖 `OCC`/`REF`/`T_LB`/`T2`/`HASH`/`BOUND`/`RESERVE`，且 `--selftest` 全部故意破坏变异 100% 检出失败。验证：`python3 scratch/2026-12-28-operator-whitebox-research/formal_check.py && python3 scratch/2026-12-28-operator-whitebox-research/formal_check.py --selftest`。
4. 当对全仓 50 份 `.db`（去重 43 场、439 步）运行离线轨迹模型检验时，7 项状态机与净预算不变量违例数为 0，且全部 `.db` 文件检验前后 SHA-256 不变。验证：`python3 scratch/2026-12-28-operator-whitebox-research/formal_check.py --verify-ledgers`。
5. 当在 `winHome`（RX 7900 XTX）与 `px-ts`（MetaX N260）运行物理公理微核并执行全仓门禁时，双卡实测满足 `T_meas >= T_lb` 与共享内存/VGPR 阶跃律，全仓门禁全绿。验证：`make test && make test-race && make check`。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | P1+P2：分方向物理下界、0 线程驻留边界、仓内 Rust/Go 形式化属性测试与执行者登记 | 1,2 |
| M2 | P3+P4：Z3 全域证明器、`formalization.md` 全域对齐、全仓 43 场账本轨迹模型检验与 100% 变异自检 | 3,4 |
| M3 | P5：RX 7900 XTX + MetaX N260 真机物理公理微核实测、独立子代理规格审查、门禁与归档推送 | 5 |

## 待决定

- 无（用户已通过 `/goal` 授权全部自主设计并落地，按默认值执行）。
