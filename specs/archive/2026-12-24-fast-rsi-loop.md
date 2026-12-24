# Fast RSI Loop：极速评测早停、单调保序、零重测分桶合成与 Helium 闭环

状态：已交付　日期：2026-12-24　时间预算：1 个会话（估计 1–2 小时）

## 问题

`Campaign RSI vNext`（`0af1691`，L4 `5.907x`）审查暴露出 4 项阻碍快速实验迭代的缺陷：（1）常驻 T2 在每轮计时重复跑双输入正确性、落盘 16K 浮点 Oracle 与全目录 `.cubin/.hsaco` 哈希，且 `|t1Gain|<2%` 时把全量 37 个 shape 无脑升至 8 对（16 轮）配对，`silu_and_mul` 单算子耗 `1009s` GPU / `2207s` 墙钟；（2）`moe` 在 `tl.exp` 后选 `top-k` 致鲜种 `confirm` 1-ULP 近并列索引翻转（`NOT_CONFIRMED`），且导出未强制拦截未确认节点；（3）`campaign_next` 未透出硬件 L2/SM 物理边界与单 shape 回退（如 `silu_and_mul` `0.894x`），`campaign_sweep` 合成重测全部历史节点且未在收官前自动救场；（4）PTX 内联汇编未在非 CUDA 架构（ROCm `gfx1100` / MetaX `C600`）拦截。

## 目标

1. T0 `lint` 在非 CUDA 目标架构（如 `gfx*` / `maca*`）下拦截 NVIDIA 专属 PTX `inline_asm_elementwise`，并补齐 RX 7900 XTX（`gfx1100`）硬件 profile 的 L2/CU/wave 物理参数。
2. 适配器常驻 worker 对同 `(source_sha256, case, seed)` 复用预检正确性与二进制签名走纯计时+末轮回放快路径，并在整数 `top-k` 近并列翻转时（不放宽相等门禁）输出“先在原始 logits 选 top-k 保序”精准根因诊断。
3. `internal/funnel` T2 支持多 shape 两阶段自适应早停与仅对 `INCONCLUSIVE`/`NOISY` 子集 case 追加配对（selective top-up），多 shape `score` 评测耗时降低 `>=50%`。
4. `internal/search` 首屏透出硬件 L2/SM 准则与单 shape 回退列表，`campaign_sweep` 锚点快筛+零重测缓存直通按桶合成，`campaign_finish` 前自动尝试按桶合成消除单 shape 回退，`campaign export` 强制只导出 `CONFIRMED` 冠军。
5. 用 `Gemini Helium (Medium)` 在真机 GPU（`winHome` RX 7900 XTX `gfx1100`）完成“实验 → 轨迹分析 → 吸收修复 → 二次迭代”快速闭环并完成独立对照审查。

## 非目标

- 放宽整数输出（`topk_ids`）严格相等容差，或修改官方 `atrex-bench-v0.1.0` 评测脚本。
- 解冻 `internal/orchestrate` 内层代码代理或覆盖已封存的 `scratch/2026-12-23-colab-l4-baseline`。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 下三角分层：静态跨架构 PTX 规则在 `crates/karsi-core/src/lint.rs` 与 `internal/verify`；硬件参数在 `hardware/profiles/` 与 `internal/memory`；GPU 监控保持在 `internal/probe`；评测配对早停在 `internal/funnel`；工具定义在 `internal/tools`；SQLite 账本在 `internal/store`；GPU 槽位调度经 `internal/scheduler`；本任务不新增 `internal/gateway` HTTP 出站。
- 全部改动须通过 `./scripts/arch_lint.sh`、`./scripts/real_boundary_audit.sh`、`cargo test --workspace`、`go test -race ./...`。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| 保持 `topk_ids` 跨边界与非等权零容差，仅对同 top-k 集合内参考权重 bit 级全等的并列置换消歧，并在 `export` 硬拦 `NOT_CONFIRMED` | 2026-12-24 实测发现 `case=9` 鲜种输入出现同值 `0x3fdc70ba` 且 GPU `aten::topk` 的 8 元素 `BitonicSort` 不保下标序；严格集合+bit 全等消歧既消除参考不稳定排序假阴性，又严拒越界/重号/错选 | 放宽整数不等比例容差：掩盖真实越界与错选专家 bug |
| 常驻 worker 预检后走纯计时+回放快路径，且 T2 仅对未收敛子集 case 追加配对 | 砍掉 80% 重复双输入校验、磁盘 JSON 序列化与已收敛 shape 的陪跑 L2 刷写 | 全局减少所有 shape 采样或关闭 L2 flush：牺牲边界候选统计显著性与冷态口径 |
| `campaign_sweep` 直接复用账本缓存 `CaseLatenciesUs` 计算按桶合成，仅对合成胜出源码测 1 次 GPU | 历史节点配对延迟已在同路由实测，`O(1)` 组合寻优零额外 GPU 浪费 | 对账本内 N 个历史节点逐个全量重跑 GPU：多 shape 算子耗时成倍膨胀 |
| 快速迭代实验模型切换为 `Gemini Helium (Medium)`，真机采用在线的 `winHome` RX 7900 XTX（`gfx1100`） | 兼顾低成本高响应速度与跨厂商（非 NVIDIA PTX）泛化真实边界验证 | 继续用慢模型单跑 L4：单轮 2.5 小时无法高频“实验-分析轨迹-吸收” |

## 设计矩阵

| 目标 \ 设计参数 | P1 `lint.rs` 跨架构 PTX 门禁与 `gfx1100` 硬件库 | P2 常驻计时快路径与近并列 `top-k` 诊断 | P3 `internal/funnel` 多 shape 早停与子集 Top-Up | P4 零重测分桶合成、回退透出与 `CONFIRMED` 导出 | P5 `Helium` 真机两轮轨迹吸收闭环 |
|---|---|---|---|---|---|
| 1 跨架构 PTX 门禁与硬件 profile | X | | | | |
| 2 常驻快路径与近并列 `top-k` 诊断 | X | X | | | |
| 3 多 shape 配对早停与子集 Top-Up | X | X | X | | |
| 4 零重测合成、回退透出与确认导出 | X | X | X | X | |
| 5 `Helium` 真机快速迭代闭环 | X | X | X | X | X |

## 验收标准

1. 当目标架构为非 CUDA（如 `gfx1100` 或 `maca`）且源码含 PTX `inline_asm_elementwise` 时，`karsi-verify lint kernel` 拒绝并提示改用可移植 Triton 算子；`sm_89` 下保持通过，且 `gfx1100` 硬件 profile 被正确匹配加载。验证：`cargo test --workspace` 与 `go test ./internal/verify/... ./internal/memory/...`。
2. 当常驻 worker 在 T2 连续测量已预检源码时，跳过重复双输入 check 与磁盘 Oracle 重写但保留 `post_bench_replay`；当整数索引出现跨 top-k 边界或非 bit 全等权重的微量翻转时判定 `correct=false` 并返回单调保序根因诊断，仅在同 top-k 集合且参考权重 bit 级全等时消歧 GPU `aten::topk` 不稳定排序。验证：`pytest examples/atrex_triton_adapter/test_karsi_official_adapter.py`。
3. 当多 shape 战役运行 T2 `score` 时，首轮平衡窗口已全收敛的 case 不在 `topUpT2` 重复刷 L2 陪跑，相同候选的适配器总 case 测量数较全量 8 对下降 `>=50%`。验证：`go test ./internal/funnel/...` 与真机算子计时对账。
4. 当账本存在互补节点或单 shape 回退时，`campaign_next` 透出 `hardware_facts` 与 `regressed_cases`，`campaign_sweep` 零重测历史节点完成合成并仅测合成源码，`campaign export` 拒绝导出 `NOT_CONFIRMED` 战役。验证：`go test ./internal/search/... ./cmd/kernel-agent-rsi/...`。
5. 当用 `Gemini Helium (Medium)` 在 `winHome` RX 7900 XTX 跑代表算子两轮快速实验-轨迹分析-吸收闭环时，产出的获胜内核全部通过 `CONFIRMED` 与跨架构零 PTX 校验，单算子平均战役墙钟压至 `<=8` 分钟。验证：`scratch/2026-12-24-helium-fast-rsi/` 账本与对账报告。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M1 | `lint.rs` 非 CUDA PTX 门禁与 `rx7900xtx-gfx1100.json` 硬件 profile | 1 |
| M2 | 常驻 worker 预检缓存快路径与 `top-k` 近并列翻转单调保序诊断 | 2 |
| M3 | `internal/funnel` 多 shape 自适应早停与未收敛子集 case Top-Up | 3 |
| M4 | 硬件/回退首屏透出、锚点快扫+零重测按桶合成与 `campaign export` `CONFIRMED` 硬门禁 | 4 |
| M5 | `winHome` RX 7900 XTX `Gemini Helium (Medium)` 两轮快速实验-轨迹分析-吸收闭环与独立审查 | 5 |

## 待决定

- 快速迭代实验真机默认采用在线的 `winHome` RX 7900 XTX（`gfx1100`）跑 `Gemini Helium (Medium)` 两轮闭环，同时停掉本机已断连的 `18765` Colab 空转心跳进程（按默认值执行）。
