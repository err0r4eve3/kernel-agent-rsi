# AKA 改版团队共享包：静态预检、评测护栏与带否决门知识库

这个共享包给使用阿里 AKA（Atrex Kernel Agent）各类改版的同事直接复用。所有脚本只依赖 Python 3 标准库，无需安装 Go 或 Rust。

## 先看核心结论

不要把原始知识库直接整份塞进 Agent 的提示词。

在 RX 7900 XTX 上，用同一个弱模型（`deepseek-v4.1-flash`）、每个算子限时 300 秒、对两个未接触过的开源算子（Meta Muse 和 MM-DiT）做四轮交替 ABBA 实测：

- 直接喂无否决门的旧知识库：`4.193x`，未缓存输入 `175.6K` token。高代价 MLA 技巧被普通 GQA 误用，拖慢了算子并撑爆了上下文。
- 加上硬件与信号否决门、分阶段检索、静态预检和上下文脱水：`16.524x`（`2/2` 确认），未缓存输入降到 `41.4K`（`-76.4%`）。同场对比原生 AKA（`15.414x`，未缓存输入 `91.9K`）整体高出 `8.2%`。

本包把三件配套组件打包在一起：零 GPU 静态预检（`aka_t0_lint.py`）、评测防误杀护栏（`aka_rsi_kit.py`）和带前提条件的知识库（`gpu_wiki_clean13/` 与 `karsi_cards/`）。

## 目录结构

| 文件 / 目录 | 作用 |
| --- | --- |
| `aka_t0_lint.py` | 零 GPU 静态预检和死循环拦截。拦下非 `tl.constexpr` 模块常量、假 PyTorch 代理、`.item()`/`.nonzero()`、跨架构 PTX、Wave64 下的 32 位掩码、测试集形状字典，以及重复/ABAB 震荡提交 |
| `aka_rsi_kit.py` | 评测护栏（`2^k` 满量程浮点归一化、`.clone()` 前别名与 stride 校验、ABBA 轮次与 L2 清零字节数）、带否决门的 `query-kb` 检索器，以及 `clean-1.3` 格式导出器 |
| `gpu_wiki_clean13/` | 已转换成 AKA `gpu-wiki` `clean-1.3` 结构的卡片 JSON，可直接走 `wiki-gate` 检查并入库 |
| `karsi_cards/` | 保留完整 `stage`、`cost_veto`、`requires_signals` 字段的原始精选卡片，配合 `aka_rsi_kit.py query-kb` 使用 |

## 按你的 AKA 分支直接接入

### 分支 1：AKA v0.4 Light（`aka optimize` + `tools/sandbox.py` + `gpu-wiki`）

1. 在沙箱提交 `evaluate` 前，先在本地跑一次零 GPU 预检：

```bash
python3 aka_t0_lint.py --arch gfx1100 --require-triton --history-file .aka_stuck.jsonl kernel.py
```

退出码为 `1` 表示静态错误，退出码为 `2` 表示重复提交或 ABAB 震荡。两者都应直接把打印的行号和建议退回给编码 Agent，不要发往 GPU。

2. 用 AKA 自带的 `wiki-gate` 导入知识卡前，先做查重匹配：

```bash
python3 gpu-wiki/skills/wiki-gate/scripts/gate.py --match --input gpu_wiki_clean13/<card>.json
```

3. 如果想用带信号否决门的检索替代裸 BM25，改为按阶段和信号查询：

```bash
python3 aka_rsi_kit.py query-kb --kb-dir karsi_cards --arch gfx1100 --stage draft "attention sliding window decode"
# 只有实测出现精度误差时，才解锁高代价残差恢复卡：
python3 aka_rsi_kit.py query-kb --kb-dir karsi_cards --arch gfx1100 --stage refine --signals precision_fail "residual bf16"
```

### 分支 2：`aka-for-rsi` 分支（`aka task` + `contract/judge.py`）

在 `contract/judge.py` 中直接导入护栏函数：

```python
from aka_t0_lint import lint_kernel_source
from aka_rsi_kit import (
    abba_round_schedule,
    check_storage_and_layout,
    power_of_two_fullscale_divisor,
    recommended_l2_flush_bytes,
)

# 1. 提交前静态拦截
res = lint_kernel_source(open(cand_path).read(), arch=target_arch, require_triton=True)
assert res["passed"], res["diagnostics"]

# 2. 在 .clone() 前拦截输入/参考缓冲性别名、dtype 降级和 stride 篡改
errs = check_storage_and_layout(cand_out, inputs, ref_out)
assert not errs, errs

# 3. 高幅值低精度输出按精确 2^k 归一化后再送入 Oracle（保尾数与 ULP 比例）
div = power_of_two_fullscale_divisor(float(ref_out.abs().max()), is_low_precision=True)
cand_scaled, ref_scaled = cand_out.float() / div, ref_out.float() / div

# 4. 四轮交替 ABBA + L2 清零（至少 4 倍 L2，默认 256 MiB）
flush_bytes = recommended_l2_flush_bytes(gpu_l2_bytes)
order = abba_round_schedule(pairs=4)
```

### 分支 3：早期 v0.2 / v0.3 国产卡改版（C600 / MACA / 昇腾）

- **零二进制依赖模式**：直接把 `aka_t0_lint.py --arch maca`（会拦 32 位 warp 掩码 `0xffffffff` 和误写的 NVIDIA PTX）和 `aka_rsi_kit.py query-kb --arch maca` 挂到提交脚本前面。
- **旁路二进制模式**：如果需要 Rust 词法级 T0 检查和 Go 统一检索，改用同目录发布的 `kernel-agent-rsi-*-linux-amd64.tar.gz`，直接调用 `bin/karsi-verify lint kernel` 和 `bin/kernel-agent-rsi kb search --arch maca`。

## 团队 RSI 四条执行规则

1. **优先沉进代码检查，少堆提示词**：同一类失误出现两次以上，按“接口防呆 > 静态预检 > 评测护栏 > 知识卡文字”的顺序往下沉。弱模型很容易忽略提示词，但绕不开提交入口的静态检查。
2. **只从确认通过的赢家提炼经验**：未经鲜种复测确认的分数不进正向知识库。负向避坑卡必须写满至少 40 字的硬件、编译器或资源原因，且不能写“在这个算子上慢了”或“测试无收益”这类空话。
3. **高代价技巧绑触发信号，经验池设上限**：双段 BF16 残差拆分、Split-KV 等技巧默认不进首轮草稿，只在命中 `precision_fail` 或 `mla_latent_kv` 时解锁。活跃经验池保持上限（如 24 条），连续负贡献自动淘汰。
4. **任何改版改动都跑同预算盲跑 ABBA**：改提示词、加知识卡或改评测规则后，固定同一个模型和相同时间/提交预算，在 2 到 6 个代表算子上从原始参考实现出发做四轮交替 ABBA，同时看几何平均加速比、最差单形状比值和未缓存输入 token。

## 常见问题

- **为什么不建议把算子题名写进 `SKILL.md` 或系统提示？**
  换一道算子就会把旧配方硬套上去。AKA 官方 `Evolver` 也做了同样限制：常驻协议层改动必须通过“换掉算子、形状和芯片后仍成立”的检查。
- **如何在本地跑本包的全部单测？**
  在包含 `test_aka_share_kit.py` 的仓库里运行 `python3 -m unittest discover -s examples/aka_share_kit -p 'test_*.py'`。
