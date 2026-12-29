# Mistral-5 v3 五路轨迹与全图回迁复盘的框架 RSI 收口

状态：已交付　日期：2026-12-30　时间预算：1 个会话

## 问题

N260 Mistral-5 `v3` 五路 Neon 战役（48 次提交，`5/5 CONFIRMED`）及 `llama.cpp` 全图回迁暴露四项缺口：(1) `KP40` 与 `xcore` 知识卡笼统写成反序 `(b, a, c)` 而未区分输出矩阵行主序与列主序，误导 `gdn-wy`（4 次）与 `q8-mmvq`（1 次）产生 5/7 次 `FAIL_CHECK`，且缺 `MXFP4->FP16` 5 指令解包、双波 `D`-Split、Chunked WY 及全图回迁三大门禁卡；(2) `evalQuick` 未在获取 GPU 锁前做 CPU `Precompile` 与 `RESOURCE_CLIFF` 预检（`dsa-mqa` `544B` 栈溢出白跑 `40.2s` 快检后才在 `score` 毫秒级被拦）；(3) 单形状路由 `routeSingle` 快检在首例算错或 `OracleGate` 失败后仍继续跑完大形状（`mxfp4-moe` 3 次慢失败各耗 `44–59s`）；(4) `campaign_sweep` 对最终合成的 `bucket-router` 误套用 `25s` 单旋钮超时上限，截断多形状编译型 C++/MACA 分桶路由校验，漏掉 `q8-mmvq` `+6.73%` 现成合成空间。

## 目标

1. 在 L0 修正 `KP40` 与 `xcore` Matrix Core 知识卡的行/列主序输出坐标方程，并新增 `v3` 硬件原语与服务图回迁边界知识卡。
2. 在 L1/L3 实现 `CompilerDiagReport` 寄存器与溢出指标回填及快检获取 GPU 锁前的 CPU 预编译与 `EvaluateResourceCliff` 静态阻断，补齐 C++/MACA 白盒遥测并对齐 `quick` 与 `score` 资源悬崖门禁。
3. 在 L3 `routeSingle` 单例逐形状测量路径实现首个正确性或 `OracleGate` 失败即停，消除大形状陪跑慢失败。
4. 在 L3 分桶合成校验解除 `bucket-router` 的 `25s` 单旋钮硬截断、同步 MACA 首屏红线，并在 `v3` 真实算子夹具与全套门禁上闭环验证。

## 非目标

- 新增任何 CLI 子命令、CLI flag、MCP 工具或修改 `internal/store` 的 SQLite 表结构（`SchemaVersion = 16` 保持不变）。
- 改变 `internal/gateway` 出站协议、`internal/scheduler` 排他锁协议，或直接修改外部 `llama.cpp` 仓库。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角依赖：词法与资源差分归 `internal/verify`，知识检索归 `internal/kb`，倍数换算归 `internal/memory`，子进程与原子写归 `internal/proc`，存储归 `internal/store`，探针归 `internal/probe`，工具面归 `internal/tools`，设备调度归 `internal/scheduler`。
- `< MaxSpillDeltaBytes`（默认 `256B`）的轻度溢出在 `quick` 中仍放行测时并输出溢出告警，仅对 `EvaluateResourceCliff` 判定 `Blocked` 的硬悬崖前置阻断；`ablate` 模式继续跳过正确性早停。
- 全量通过 `make test`、`make test-race`、`make check`（`A1–A10`、`C1–C20` 及 `--selftest`、`karsi-verify leak-check` 0 命中）。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 按输出布局写明行主序传 `(a, b, c)`、列主序 `dst[col*M+row]` 传 `(b, a, c)` | 根治 `gdn-wy` 与 `q8-mmvq` 因行列主序混淆触发的 5 次 `FAIL_CHECK` | 仅保留口头提示删掉 `KP40`：会退回 `nvcuda::wmma` 16 次慢失败 |
| 2026-12-30 `evalQuick` 锁外执行 `CompileResults`+`EvaluateResourceCliff` 且 L1 `ExtractCompilerResourceStats` 回填 `NRegs`/`NSpills` | 编译失败与 `>=256B` 溢出零持锁返回，并修复 CLI 适配器复用产物时 `48/48` 寄存器与溢出遥测为空 | 所有非零溢出一律在 `quick` 拒测：会剥夺轻度溢出候选的耗时与 `spill_warning` 参考 |
| `measureVia` 的 `routeSingle` 非消融路径在首例 `!Correct` 或 `!auditOracleOut` 时立即终止后续形状 | 将 `mxfp4-moe` 类 `Q8_1` 精度违例从 `44–59s` 压至单小形状秒级返回 | 跳过 `OracleGate` 留到 `score` 再查：会造成 `quick->score` 误升格 |
| `campaign_sweep` 仅对 `knobs` 候选施以 `25s` `trialCap`，`bucket-router` 复用剩余 `effDeadline` | 多形状 C++/MACA 合成路由编译加全形状校验需 `35–55s`，`25s` 上限必误杀 | 全局取消 `knobs` 的 `trialCap`：单个慢旋钮会饿死同轮其余参数试验 |

## 设计矩阵

| 目标 \ 设计参数 | P1 L0矩阵布局与v3知识卡 | P2 L3快检锁外预编与悬崖阻断 | P3 L3单例测量失败早停 | P4 L3合成超时解除与全量验收 |
|---|---|---|---|---|
| 1 L0矩阵坐标与知识卡 | X | | | |
| 2 L3快检锁外预编与阻断 | X | X | | |
| 3 L3单例测量失败早停 | | | X | |
| 4 L3合成修复与全量门禁 | X | X | X | X |

## 验收标准

1. 当 MACA C++ 触发 `KP40` 或检索 `xcore` 知识卡时，系统明确给出行主序 `(a, b, c)` 与列主序 `(b, a, c)` 输出坐标方程，新增 `v3` 知识卡绑定 `derived_from` 与 `evidence.jsonl` 且开启 `kb_holdout_same_task` 时对同题自动屏蔽。验证：`cargo test --manifest-path Cargo.toml && go test ./internal/kb ./internal/search -run 'TestKB|TestMACA'`。
2. 当适配器支持 `Precompile` 且 `campaign submit --purpose quick` 提交编译失败或触发 `EvaluateResourceCliff`（如 `+544B` 栈溢出）的候选时，系统在获取 GPU 排他锁前返回 `FAIL_COMPILE` 或 `RESOURCE_CLIFF`（GPU 持锁次数为 0）。验证：`go test ./internal/search -run 'TestQuickPrecompileBeforeLockAndResourceCliff'`。
3. 当单形状适配器（`routeSingle`）执行非消融 `quick` 且首个 case 校验失败或未通过 `OracleGate` 时，系统立即停止后续大形状测量并返回 `FAIL_CHECK`。验证：`go test ./internal/search -run 'TestQuickRouteSingleFailFastOnCheckOrOracle'`。
4. 当多形状 C++/MACA 战役在 `campaign_sweep`（含 `Finish` 前自动合成）生成 `bucket-router` 且单次编译校验耗时超过 `25s`（在 `wait_seconds` 内）、或输入 `v3` `launch_q8_0_mmvq_xcore` 真实双专长核时，系统不因 `25s` 上限截断并成功合成单调分桶路由通过 `c++ -std=c++17 -fsyntax-only` 及全套门禁。验证：`make test && make test-race && make check`。

## 待决定

- 无（按默认值执行）。
