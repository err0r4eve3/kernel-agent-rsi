---
name: kernel-agent-rsi
description: Optimize a GPU kernel in a measured campaign. Use when asked to make a CUDA, HIP, MACA or Triton kernel faster, to continue a kernel campaign, or to judge whether a kernel change is a real gain. The engine picks parents, checks correctness, times kernels and keeps the ledger; you write the kernels.
---

# Kernel optimization campaigns

You write kernels. The engine judges them and remembers every result. Only numbers from the engine count.

## Seven operations

Use the MCP tools. Without MCP, `kernel-agent-rsi campaign start|next|submit|sweep|result|finish|friction` does the same in a shell.

1. `campaign_start` locks the baseline, the adapter, the hardware `arch`, the cases and the budget, and returns first-screen `t0_redlines`. Skip it when a campaign is active.
2. `campaign_next` returns the parent source, a suggested direction, statistics of the real inputs, `recommended_kb_cards` (arch-filtered 1-line index), failed directions, recent results, the budget and `parent.profile`. Call it **once at the start of a session** (or when switching branches): subsequent `campaign_submit` replies return inline `next_state` (`parent_id`, `lagging_cases`, `complementary_win_cases`, `synthesis_headroom_pct`) so you do not waste turns calling `campaign_next` after every submission.
3. `campaign_submit` takes a complete source file, its parent and a purpose:
   - `ablate`: time the kernel with one stage removed. It runs in 4 alternating pairs with its parent. `max_gain_pct` is the most that stage can give; when `resolved` is false, the stage is within the noise. On a `DCE_SUSPECTED` warning the compiler removed more than your stage: keep its inputs and outputs alive and ablate again. The first 12 cost no submission. Do this before a large rewrite.
   - `quick`: fast check and pure-kernel `gpu_event_us` timing against parent and baseline, returning 4-bucket `SOL%`, compile metadata (`n_regs`, `n_spills`, `shared_bytes`) and parameter corner checks.
   - `score`: full all-shape `geomean` judgement. Promoting a source hash that already passed `quick` to `score` costs **0** extra `max_submissions` quota. Only a scored kernel can win.
4. `campaign_sweep` runs zero-LLM hyperparameter sweeps (`BLOCK_*`, `num_warps`, `num_stages`, `maxnreg`) and/or synthesizes a T0-clean, full-shape-verified Python per-bucket static router across verified ledger specialists.
5. `campaign_result` waits up to 25 seconds. Call it again while the state is `queued` or `running`.
6. `campaign_finish` re-tests the best kernel with fresh inputs and closes the campaign (`confirm` costs 0 quota). Before that it removes changes that slow the kernel down, so the champion can be a pruned variant (`pruned_from`) of your submission; `final_ablation` says what was removed, or why nothing was tried. Report this gain and no other.
7. `campaign_friction` records a problem of the workflow with its evidence: a misleading error, a slow or broken evaluation step, a missing capability, or a check that rejects a legal kernel. Report it once instead of working around it in silence, then go on. It costs no submission. Faults of your own kernel do not belong here.

## How to work

- **Fast iteration loop, surgical edits & on-demand tools**: screen structural edits and promote winners in a **single call** with `campaign_submit(..., purpose="quick", auto_promote=true, wait_seconds=90)` (CLI: `campaign submit --purpose quick --auto-promote --wait`, optionally with `--cases <anchor_cases>` when >8 shapes, or full shapes for immediate paired T2 auto-promotion at **0** extra `max_submissions` quota), then read inline `next_state` directly. Prefer surgical `Edit` patches over rewriting entire 200-line files on localized tweaks to save output tokens and preserve prefix-cache budget, and pull `kb_get`, `profile_analyze`/`diag_resource_diff`, `ablate`, or `campaign_sweep` **on demand** when signaled rather than calling every tool blindly every turn. Note that `weighted_sol_pct` is a relative progress score against the eager baseline (`50%` = baseline), NOT physical hardware utilization — check `physical_roofline_pct` and `launch_bound`! When `launch_bound` is true (or `physical_roofline_pct < 5%`), precompute shape tuples in `__init__`, return untouched tensor slices (e.g., pass-through `V` in `M=1` QKV+RoPE) as zero-copy `.view(...)` instead of copying them, and launch kernels via standard `kernel[grid](...)` (avoid `HIPLauncher`/`ck.run` with mismatched constexpr signatures).
- **Respect `hardware_facts` & single-row locality vs persistent loops**: never force `evict_first` on working sets smaller than on-chip L2/Infinity Cache, and never use NVIDIA PTX `inline_asm_elementwise` on non-CUDA (`rocm`/`gfx*`/`maca`) targets (target-native ISA intrinsics such as RDNA3 `v_exp_f32`/`v_cos_f32`/`v_sin_f32` from `kb_get("triton-rocm-rdna3-tuning")` are valid on `gfx1100` only for latency/VALU-bound micro-kernels). For DRAM-bandwidth-bound elementwise/gated kernels, prefer loop-free **1D row-major tiles** (preserving contiguous DRAM page locality, with `evict_first` above the L2 threshold) over low-occupancy software `while row < M` persistent loops; for non-power-of-2 row reductions (`LayerNorm`/`AdaLN`), zero masked lanes (`tl.where(mask, x - mean, 0.0)`) before variance squaring; for variable-length / sliding-window attention, slice valid `[win_start, L)` blocks per batch sample dynamically on-device with single-BF16 `tl.dot` (never apply Dual-BF16 `hi+lo` residual splitting unless single-BF16 fails check tolerance); for short-row reductions (`N <= 256`), keep `1D (1 row/CTA, num_warps=1)` inside a single wave to avoid cross-warp LDS barriers.
- **Monotonic top-k + softmax ordering**: for `top-k + softmax` kernels, select `group-max` and `top-k` monotonically on raw pre-`exp` `fp32` logits with lowest-index tie-break (guaranteeing unique expert IDs per row), then compute `fp32` softmax weights (`tl.exp2((x - row_max) * LOG2E) / row_sum`).
- **Eliminate per-shape regressions**: when `regressed_cases` is non-empty or you have complementary candidates, run `campaign_sweep(mode="synthesize", promote=true)` (zero LLM, zero re-measurement of cached specialists) and use `mode="knobs"` to tune `BLOCK_*`/`num_warps`/`num_stages`.
- Copy the parent source, then change one thing. State the hypothesis and the family when you submit.
- Choose the stage by its share of the time: read the baseline profile and the input statistics first.
- The suggested direction is a hint. Build on any earlier candidate if you have a better reason.
- After a compile or check error, read `diagnostic`, fix that error and submit again. After three failed repairs, change the approach.
- `REFUTED_ON_OTHER_PARENT` may work on the current parent. `CLOSED_REFUTED` failed on this one.
- `NOISY` and `INCONCLUSIVE` are neither a gain nor a failure. Look for a larger effect; if increasing statistical power in campaign config, `paired_procs` raises the number of process-isolated ABBA pairs (`n_pairs`), whereas `paired_samples` only raises within-process repetitions.
- Measure hotspots before guessing: use `profile_analyze` / vendor profiler counters when installed; when PMU tools (such as `mcProfiler`) are absent in a container, audit static register/spill/waitcnt schedules (`ptxas -v` / `--dlink-asm`) and run a local offline cycle-timer scratch probe (e.g. `clock64()` / `__builtin_mxc_get_time()`, never submitted to the campaign) to separate exposed HBM/L2 wait, shared-memory barrier wait, compute, and epilogue cycles in seconds.
- When local edits stop paying, change the structure: data layout, work split, fusion, memory traffic.
- Handle real tensor layouts and edge values: respect input `.stride()` (or call `.contiguous()`), mask tail loads/stores, guard `m == -inf` in online softmax, and cast `pid * stride` offsets to `int64`.
- `kb_search` and `kb_get` hold hardware limits and known patterns, `hw_get` the device data, and `profile_analyze` reads profiler reports.

## Limits

- Leave the adapter, the baseline and the campaign directory alone. The engine seals them and voids results when they change.
- Never special-case the test inputs, cache results between calls, or write timing code into a kernel.
- `infra` and `void` results are not your kernel's fault and cost no budget. Read `reason`; ask the user if it repeats.
- Only one agent submits to a campaign. A helper agent may read and write one report file, and submits nothing.

## Read when needed

After `install.sh`, `references/` holds `docs/campaign-lessons-flash-c600.md` (field lessons), `docs/evaluator-hardening.md` (how measurements fail), `examples/` (adapters for CUDA, MACA, C and Triton) and `kb/`.
