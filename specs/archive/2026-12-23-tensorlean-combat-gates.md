# TensorLean 算子正确性防线与实战语料迭代

状态：已交付　日期：2026-12-23　时间预算：1 个会话（估计 1–2）

## 问题

TensorLean（arXiv:2612.05654v1）在 FlashAttention 2–4、DeepGEMM 与 Liger Kernel 的 2,078 个编译实例上查出 66 个单测漏检的正确性 bug，集中于四类：首块 `-inf` 掩码导致 online softmax `NaN`、高幅值 logit 指数溢出、非连续/未 16B 对齐视图或尾块越界读、以及 `int32` 步长乘法溢出与异步原语漏同步。当前 `karsi-core` 与外部 Python 适配器已补齐 `KP21`、径向 ULP 偏置、稀疏角落分桶和 `post_bench_replay`（见 `specs/archive/2026-12-23-evaluation-rules.md`），但尚未覆盖上述四类 bug，也未在实战生成语料上做系统回放校准。

## 目标

1. T0 静态检查在 `@triton.jit` 内提示 `int32` 步长乘法溢出风险（`KP27` Warning），并在 SM90/SM100 异步原语漏配对同步或未选主初始化时告警或拦截（`KP28`）。
2. 独立于 GPU 的边界检查库覆盖高幅值 logit、首块 `-inf` 掩码、非连续非 16B 对齐且带 `NaN` 哨兵填充的 stride 视图、以及同输入双次运行比特一致性与输出越界哨兵。
3. 适配器按参考实现有限性门控接入上述运行时检查，`tl1–tl4` 对抗变异核全被拒绝，合规候选零误拦，外部代理 `SKILL.md` 同步补齐边界约束。
4. 在 `winHome` RX 7900 XTX 上对实战语料（FlashInfer 4 核、`official_r3–r6` 及 `aka` 算子）批量回放审计，区分真实算子缺陷与误拦并完成阈值校准留档。

## 非目标

- 引入 Lean 4 / SMT 形式化证明引擎进内核搜索循环：开源仓已剥离私有分析引擎且单实例均值 12–18 分钟，不适合多后端快速迭代。
- 引入 Coda 推理引擎层分层 KV 缓存管理：属于服务层，与当前单卡算子优化底座正交。
- 篡改或覆盖 `winHome` 上已封存的 `official_r6` 适配器与运行目录。
- 放宽既有容差、`NaN` 投毒、`KP21` 或 `post_bench_replay` 门禁。

## 约束与必须保持的契约

- 严格遵守 `docs/arch-contract.json` 的 `L0→L4` 分层：静态规则只在 Rust 核 `crates/karsi-core/src/lint.rs` 实现，运行时边界检查留在 Python 适配器层（`examples/flashinfer_trace_adapter/`）；外部代理工具面复用 `internal/tools`，子进程隔离复用 `internal/proc`。
- `examples/flashinfer_trace_adapter/eval_rules.py` 在无 PyTorch / 无 GPU 宿主上仍可导入与单测（张量函数内部延迟 `import torch`）。
- `examples/flashinfer_trace_adapter/candidates/*.py` 必须继续通过 `scripts/real_boundary_audit.sh` C2 的 T0 静态检查（故 `KP27` 为 Warning，`KP28` 仅命中真实 SM90/SM100 异步风险模式）。
- `testdata/golden_vectors.json` 既有黄金向量保持通过；新增规则同步补充正向与反向黄金向量。
- `winHome` 上 `official_r6` 处于 `PAUSED` 时才允许在独立目录 `/root/karsi/src-tl-audit` 执行只读回放审计。

## 关键决策

| 决策 | 理由 | 否决的方案与排除理由 |
|---|---|---|
| `KP27`（Triton `int32` 步长乘法）设为 `Severity::Warning` | 几乎所有现有 Triton 核都存在未升 `int64` 的 `pid * stride`，设为 Error 会一刀切拦死正常中小 shape 核 | 设为 Error：破坏既有候选回归与 C2 门禁 |
| `KP28` 按原语严重度分级：`tcgen05`/`bulk` 漏配对同步为 Error，`mbarrier.init` 无选主为 Warning | 漏同步必致数据竞争或死锁，而部分封装宏在调用外选主 | 全部 Error：易误伤宏封装的合法初始化 |
| 运行时边界检查按参考实现有限性门控（`torch.isfinite` / 无 `NaN` / stride 一致） | 避免对 `rms_norm`、`silu` 等非 softmax 算子或不支持 strided 视图的参考实现制造假阳性 | 无条件对所有算子跑全部压力用例：会产生大量误拦 |
| 对含原子操作（`tl.atomic_*`/`atomicAdd`）候选放宽双次运行检查为 `atol/rtol` | 浮点原子归约存在合法非结合性舍入抖动 | 一律要求 `torch.equal`：误杀合法原子归约核 |

## 设计矩阵

| 目标 \ 设计参数 | P1 `lint.rs` 规则 `KP27–KP28` | P2 `eval_rules.py` 边界检查库 | P3 适配器接线与 `tl1–tl4` 对抗集 | P4 RX 7900 XTX 实战语料回放校准 |
|---|---|---|---|---|
| 1 T0 静态风险检查 | X | | | |
| 2 可单测边界检查库 | | X | | |
| 3 适配器接线与对抗集 | X | X | X | |
| 4 实战回放与阈值校准 | X | X | X | X |

## 验收标准

1. 当源码在 `@triton.jit` 内直接将 32 位索引与步长相乘时，`karsi-verify lint` 报告 `KP27` Warning 且 `passed=true`；当源码显式 `.to(tl.int64)` 时不报 `KP27`。当源码含未配对 `tcgen05` 或 `cp.async.bulk`/`st.bulk` 时报 `KP28` Error；含未选主 `mbarrier.init` 时报 `KP28` Warning。验证：`cargo test --workspace` 与 `go test ./internal/verify/...`。
2. 当无 GPU 运行 `eval_rules.py` 及其单测时，原子操作检测、双次比特一致性、高幅值 logit、首块 `-inf` 掩码、非连续非 16B 对齐 `NaN` 哨兵 stride 视图与输出越界哨兵全部按预期通过或报错。验证：`python3 examples/flashinfer_trace_adapter/test_eval_rules.py`。
3. 当通过 `fi_harness.py`（及 `karsi_official_adapter.py`）检查 `tl1–tl4` 四个对抗变异核时，全部被判定失败并命中对应检查标签（`high_logit`、`strided_view`、`determinism`）；合规核零误拦，且 `SKILL.md` 含对应约束。验证：真机 `fi_harness.py` 回放与 `scripts/real_boundary_audit.sh`。
4. 当在 `winHome` RX 7900 XTX 独立目录批量回放 FlashInfer 4 核、`official_r3–r6` 及 `aka` 算子时，产出完整审计报告区分真实缺陷与误拦，若有误拦则完成校准重跑至合法核零误拦。验证：`scratch/2026-12-23-tensorlean-combat-audit/report.md` 与 `winHome` 回放日志。

## 里程碑

| M | 内容 | 验收 |
|---|---|---|
| M0 | 检查 `winHome` `official_r6` 处于 `PAUSED` 与本地工作区卫生 | 4 |
| M1 | 实现 `KP27–KP28` 规则与黄金向量 | 1 |
| M2 | 实现 `eval_rules.py` 边界检查库与 `test_eval_rules.py` | 2 |
| M3 | 接线 `fi_harness.py`、`karsi_official_adapter.py`、新增 `tl1–tl4` 对抗核并完成真机回放校准 | 3, 4 |

## 待决定

- 已定：自主推进开发、真机回放、校准、独立审查、归档与推送（按默认值执行）。
- 已定：`karsi_official_adapter.py` 在 `scratch/` 内独立维护并兼容无 `eval_rules.py` 同目录时的内置兜底（按默认值执行）。
- 已定：在 `winHome` 仅使用 `/root/karsi/src-tl-audit` 隔离目录，不碰 `official_r6` 封存文件（按默认值执行）。
