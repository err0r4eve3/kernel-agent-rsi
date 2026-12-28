# RX 7900 XTX 上 13 个常见大模型算子深度优化记录

2026-12-28，winHome，WSL2，AMD Radeon RX 7900 XTX（`gfx1100`，ROCm 7.2，Triton 3.5.1，未锁频）。在 Atrex-Bench v0.1.0 的 13 个常见大模型算子（覆盖 `operator_importance.json` 权重约 0.89）上执行人工多假设优化与匹配种子双方向 ABBA 复验。未运行模型自主搜索或整模型端到端吞吐测试。

加速比等于同场基线核延迟除以新核延迟；每形状取 128 MiB 冷冲刷后的采样中位数（7 次，部分大形状由适配器按上限自动裁剪为 4 次，已核对每次采样前均冲刷 128 MiB），正反方向与跨形状均取几何平均。所有加速比同时报告两套口径：相对官方 PyTorch `reference.py` 的总加速比，以及相对清洁 Triton 对照或既有 `aka-bench` r2 冠军的同栈优化净增益。

## 实测总表（全部 33 组 ABBA 经 `verify.py` 校验）

| 算子 | 形状（开发/留出） | 相对 `ref` | 相对 Triton 对照 / `aka_r2` | 留出形状相对对照 | 最终核心编译资源（独立采集） |
|---|---|---|---|---|---|
| `rms_norm` | 8 / 6 | 5.555×（8/8） | 1.260× vs `v0`（6/8） | 1.327×（4/6） | 21 regs, 0 spills, 128 B |
| `silu_and_mul` | 8 / 6 | 3.647×（8/8） | 1.305× vs `aka_r2`（8/8） | 1.499×（6/6） | 66 regs, 0 spills, 0 B |
| `per_token_group_quant_fp8` | 7 / 5 | 9.751×（7/7） | 1.208× vs `v1` 原生 FP8（7/7） | 1.266×（5/5） | 34 regs, 0 spills, 32 B |
| `reshape_and_cache` | 8（全量） | 10.308×（8/8） | 1.104× vs `v0`（6/8） | — | copy 22 / scatter 5 regs, 0 spills |
| `fused_qkv_rope` | 6（全量） | 7.121×（6/6） | 1.031× vs `aka_r2`（5/6） | — | 17 regs, 0 spills, 0 B |
| `causal_conv1d` | 9（全量） | 5.326×（9/9） | 1.477× vs `aka_r2`（7/9） | — | 83 regs, 0 spills, 0 B |
| `moe_topk_gating_softmax` | 10（全量） | 2.549×（10/10） | 1.177× vs `v5` 32 位双归约（10/10） | — | 45 regs, 0 spills, 64 B |
| `topk_filter` | 8（全量） | 3.023×（8/8） | 1.284× vs `v2` 4 路 `int64`（7/8） | — | 54 regs, 0 spills, 32 B |
| `gated_delta_rule_update` | 7 / 5 | 40.718×（7/7） | 1.346× vs `v0` 递推（5/7） | 1.758×（5/5） | 89 regs, 0 spills, 512 B（`nw=1`） |
| `paged_attention_decode` | 8（全量） | 52.402×（8/8） | 1.126× vs `v0` 单头（7/8） | — | MHA 63 / GQA 225 regs, 0 spills |
| `unified_attention` | 7 / 5 | 19.910×（7/7） | 1.230× vs `v0` 精确版（5/7） | 1.428×（5/5） | 256 regs, 84 spills, 16 KiB |
| `block_scaled_mm` | 7 / 2 | 3.149×（7/7） | 7.841× vs `v0` 原生转置（7/7） | 8.316×（2/2） | 256 regs, 86 spills, 2 KiB |
| `fused_moe` | 6 / 4 | 9.253×（6/6） | 1.257× vs `v1` `BK=64`（5/6） | 1.386×（4/4） | G1 230 / G2 256 regs, 0 / 3 spills |

注：`block_scaled_mm` 在 24 GiB 显存上排除会令 `reference.py`（`torch.bmm` 中间 FP32 张量超 17 GiB）触发 HSA OOM 的超大 `M` 形状；`moe_topk_gating_softmax` 的既有 `aka_r2` 因分组路由角例回退 PyTorch eager 未通过官方角例检查，故同栈对照改用通过全部角例的 `v5`（32 位 `tl.max + tl.argmax`）。

## 经实证的 8 条 RDNA3（`gfx1100`）可复用规律与负例边界

1. **WMMA 矩阵算子的 `BK=32 + num_stages=2 + waves_per_eu=2` 占空比规律。** `block_scaled_mm` 从 `128×128×64`（1,376 spills，32 KiB LDS）改为 `64×128×32 + waves_per_eu=2`（86 spills，2 KiB LDS）并改用连续 `[BN, BK]` 载入与 `tl.trans(b)` 后，`4096³` 耗时从 `42.1 ms`（原生转换）/`11.6 ms`（`BK=64`）降至 `5.3 ms`，相对原生 Triton 提速 7.84×（留出 8.32×），相对 rocBLAS `reference.py` 提速 3.15×。同一 `BK=32 + waves_per_eu=2` 规律零改动迁移到 `fused_moe` 后，GEMM1/GEMM2 溢出从 288 降至 0/3，开发集提速 1.26×、留出集提速 1.39×。见 [GEMM 与 MoE 知识卡](../kb/rdna3-gemm-moe-occupancy-experiments.md)。
2. **连续内轴载入与标量物理块号优先。** 在 Triton ROCm 上，矩阵和缓存张量沿最后一维向量化。将行主序 `B[N, K]` 或分页 `K[BS, D]` 写成转置寻址（非连续维作轴 1）会退化为标量访存；改为连续载入再 `tl.trans()` 后，`unified_attention` 在 `L=11840` 加速 2.13×。分页注意力中以向量 `blks[None, :]` 跨多物理块 gather 会退化并放大溢出（844 spills），应按标量物理块号步进并拆分因果内部无掩码循环与对角掩码循环。
3. **重用型模板（Stencil）读操作禁用 `.cg`，单次流式读写超过 32 MiB 启用 `.cg`。** 在 `rms_norm`、`silu_and_mul` 与 `per_token_group_quant_fp8` 的单次流式场景中，对 ≥32 MiB 输入输出启用 `.cg` 将实测带宽推至理论峰值 960 GB/s 的 83%–89%。但在 `causal_conv1d`（`W=4` 重叠滑窗）中，给 `x` 的 4 次移位读加 `.cg` 破坏了 L1 重用；去掉读侧 `.cg` 仅保留写侧 `.cg` 后，`8192×14807` 耗时从 `819 µs` 降至 `684 µs`（1.20×）。见 [流式量化知识卡](../kb/rdna3-streaming-quant-experiments.md) 与 [卷积路由知识卡](../kb/rdna3-conv-rope-routing-experiments.md)。
4. **纯带宽算子上非持久化平铺网格优于持久化 `while` 循环。** `rms_norm`（79.7 vs 70.8 µs）与 `silu_and_mul`（140.4 vs 130.8 µs）的持久化 CTA 变体均在全部大批量形状上劣于非持久化一维网格，因循环内长存活寄存器降低占空比且削弱 96 CU 动态调度均衡。窄行（`H <= 1536`）应按多行合并进同一 CTA，宽行（`H >= 2048`）保持单行避免 VGPR 膨胀。
5. **无原生 FP8 指令的 `gfx1100` 上，无分支位操作编解码优于默认软件转换。** 量化侧（`per_token_group_quant_fp8`）以 IEEE-754 RNE 无分支位打包（次正规数加 `8192.0` 对齐 + 零值清符号位防 `0x80` NaN）替代 Triton 原生 `.to(float8e4b8)`，在 34 regs / 0 spills 下获得 1.21×（开发）与 1.27×（留出）净增益，在 L3 热区形状上达 1.49–1.69×。反量化侧（`block_scaled_mm`）将有限 E4M3FN 字节经 3 条位操作直接映射为缩小的 FP16（`val / 256`）并将 `65536.0` 折叠进块缩放，消除 K 循环内全部 FP32 转换。
6. **单 `wave32`（`num_warps=1`）消同步优于重中间缓冲的块状 WMMA 递推。** `gated_delta_rule_update` 先用轻量核预计算归一化 `q, k, decay, beta`，再用 `BV=8, num_warps=1` 执行单波寄存器驻留递推（89 regs，0 spills，零跨波 `s_barrier`），相对常规 4-warp 递推提速 1.35×（开发）/ 1.76×（留出）。反例：单精度状态 `atol=1e-4` 下，直接用 FP16 WMMA 做 `C=64` 块状 WY 递推导致 `0.013` 精度漂移和 4,124 spills；改用 `C=32` 双 FP16 残差 WMMA 可通过精度检查，但因 3 倍 WMMA 与 6 个 FP32 中间缓冲，在 `T=8192` 上反慢于单波递推 2.47×。见 [DeltaNet 与分页注意力知识卡](../kb/rdna3-deltanet-paged-attn-experiments.md)。
7. **寄存器级 Top-K 与 Triton 编译器敏感项。** 非负 MoE 门控概率将 `(u32_bits << 16) | (65535 - idx)` 打包进 `uint64` 单次 `tl.max` 归约，配合 `ROWS=4, num_warps=4` 突破 16 workgroup/CU 上限，较 32 位双归约（`tl.max + tl.argmax`）快 1.18×（256 专家快 1.36×）。相反，`topk_filter` 中用 `int64` 打包三路计数做 4 路二分比单比特 32 位二分慢 1.28×；且同一二分逻辑写成 `while lo < hi:` 在 Triton 3.5.1 ROCm 下寄存器从 136 涨到 216（`H=4096` 慢 1.36×），应保持有界 `for _ in range(32): if lo < hi:`。
8. **数值精度与 ROCm Triton 编译器边界。**
   - `unified_attention` 留出集暴露了 BF16 截断边界：将预缩放后的 `q` 转回 BF16 或以 BF16 执行 `P @ V` 在 1.7 亿输出元素中引发 1 个 `0.01562`（超 `atol=0.01`）的 1-ULP 误差；改为 FP32 缩放 `QK` + FP16 WMMA `P @ V` 后全部 12 个开发与留出形状通过（代价约 20% 转换开销，属精度必需代价）。
   - `fused_moe` 中将融合 SwiGLU 中间结果存为 BF16 在 `atol=1e-4` 角例漂移 `1.3e-4`；改为 FP16 存储与 FP16 WMMA 后以相同 123 TFLOPS 吞吐通过全部角例。
   - **ROCm Triton 3.5.1 已知错编译边界**：在多切分不规则 GQA 解码中，`tl.dot(p[16, 16], tl.trans(v_t[128, 16]))` 产生 `max_abs_err=1.77` 的错误结果；将 `v` 直接按 `[16, 128]` 载入后误差回落至 `0.0078`。

## 证据、知识卡与验证范围

- 4 张新增知识卡均已接入 `kb/` 并通过 `internal/kb/rdna3_common_ops_test.go` 的架构筛选（`gfx1100` 召回、`sm_90` 屏蔽）与 13 算子逐一 `HoldoutTask` 同题隔离测试：
  - [rdna3-streaming-quant-experiments.md](../kb/rdna3-streaming-quant-experiments.md)
  - [rdna3-conv-rope-routing-experiments.md](../kb/rdna3-conv-rope-routing-experiments.md)
  - [rdna3-deltanet-paged-attn-experiments.md](../kb/rdna3-deltanet-paged-attn-experiments.md)
  - [rdna3-gemm-moe-occupancy-experiments.md](../kb/rdna3-gemm-moe-occupancy-experiments.md)
- 原始内核源码、33 份 ABBA JSONL 日志、逐形状微秒明细与独立 `CompiledKernel` 资源日志保存在本地 `scratch/2026-12-28-common-ops/`（不入 Git），由 `scratch/2026-12-28-common-ops/verify.py` 逐条校验源码 SHA-256、种子一致性、正确性、角例检查、128 MiB 冲刷协议与 ABBA 对称序，输出 `scratch/2026-12-28-common-ops/verified.txt`。
- 边界声明：以上结果均来自单卡 RX 7900 XTX（未锁频）手工优化与官方单算子适配器评测；未验证知识卡在未来跨算子自主战役中的边际提升，且两方向 ABBA 不足以估计跨天频率漂移方差。
