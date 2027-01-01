---
name: kernel-agent-rsi
description: Optimize a GPU kernel in a measured campaign. Use when asked to make a CUDA, HIP, MACA or Triton kernel faster, to continue a kernel campaign, or to judge whether a kernel change is a real gain. The engine picks parents, checks correctness, times kernels and keeps the ledger; you write the kernels.
---

# Kernel optimization campaigns

You write kernels. The engine judges them and remembers every result. Only numbers from the engine count.

## Eight operations

Use MCP tools (or `kernel-agent-rsi campaign start|next|submit|restore-parent|sweep|result|finish|friction` in shell). Under `campaign run` the launcher starts and finishes the campaign, so `campaign_start` and `campaign_finish` are off.

1. `campaign_start` locks baseline, adapter, `arch`, cases and budget, returning `t0_redlines`. Skip when active.
2. `campaign_next` returns parent source, direction, stats, `recommended_kb_cards`, failed directions, budget and `parent.profile`. Call once per session; `campaign_submit` replies include inline `next_state` (`parent_id`, `lagging_cases`, `complementary_win_cases`, `synthesis_headroom_pct`).
3. `campaign_submit` takes `path`, `parent` and `purpose`. Pass inline `edits=[{search, replace}]` or `patch` (whole-file rewrites rejected unless `parent="root"`; standalone `quick`/`ablate` wait 5s, while `auto_promote=true`, `profile=true`, or `wait_seconds` wait up to 90s/240s):
   - `ablate`: removes one stage in 4 alternating pairs (`max_gain_pct` = ceiling; on `DCE_SUSPECTED`, keep outputs alive). First 12 free.
   - `quick`: fast check + `gpu_event_us` timing, 4-bucket `SOL%`, compile stats (`n_regs`, `n_spills`, `shared_bytes`) and corner checks.
   - `score`: full all-shape `geomean` judgement. Promoting a `quick`-passed hash costs **0** extra quota. Only scored kernels can win.
4. `campaign_sweep` runs zero-LLM sweeps (`BLOCK_*`, `num_warps`, `num_stages`, `maxnreg`) and/or synthesizes a per-bucket static router across specialists.
5. `campaign_result` waits up to 90s (240s in managed runs) while `queued` or `running`.
6. `campaign_finish` prunes regressing edits (`pruned_from`), re-tests the champion (`confirm` costs 0 quota) and closes the campaign. Report only this gain.
7. `campaign_restore_parent` writes the best parent, `root` or a scored candidate back into `path` before pivoting (free).
8. `campaign_friction` logs a workflow defect once with evidence (free).

## How to work

- **Fast loop**: screen and promote in one call via `campaign_submit(..., purpose="quick", auto_promote=true)` (CLI: `--purpose quick --auto-promote --wait`), reading inline `t0_warnings` (`KP44`–`KP59`), `hints`, and `next_state`. When a snapshot outlines a >6 KiB parent, read only the target symbol span via `read_hashlines(path=..., start_line=..., end_line=...)`. `weighted_sol_pct` is progress vs eager (`50%` = baseline); check `physical_roofline_pct` and `launch_bound` (precompute shapes in `__init__`, return untouched `.view(...)`, launch via `kernel[grid](...)`).
- **On-demand tools**: `read_hashlines`, `lint`, `lint_and_check_patch` (`edits`, `hashline_edits`, `param_overrides`, `autofix=true`), `diag_compiler`, `diag_resource_diff`, `diag_ptxas`, `diag_ir`, and `profile_analyze` accept workspace paths or candidate refs (`"root"`, `"best"`, `"parent"`, `<submission_id>`). Run `lint`/`lint_and_check_patch` (`KP01`–`KP59`) before risky rewrites; anchor on `baseline_profile` / `hotspot_profile`, pass `profile=true` on `campaign_submit` (`mcprofiler`/`mctracer`/`ncu`/`rocprofv3`) for unexplained slowdowns, or use `profile_analyze` offline; inspect compiler/resource shifts via `diag_compiler`/`diag_resource_diff`/`diag_ptxas` and lowered IR (`baseline_ir_path`, PTX/AMDGCN/TTGIR/`.maca_asm`) via `diag_ir`.
- **Hardware-agnostic discipline**: respect `hardware_facts` (no `evict_first` below L2 size, no foreign inline asm; fetch arch rules via `kb_search`/`kb_get`). Prefer 1D row-major tiles for bandwidth-bound ops, zero masked lanes before variance squaring, slice valid windows dynamically, follow the snapshot's Judge Contract precision probe for single-BF16 vs multi-limb splits, and keep short-row reductions inside one wave.
- **Monotonic top-k + softmax**: select `group-max` and `top-k` on raw pre-`exp` `fp32` logits with lowest-index tie-break before `tl.exp2((x - row_max) * LOG2E) / row_sum`.
- **Sweeps & discipline**: run `campaign_sweep(mode="synthesize", promote=true)` when `regressed_cases` is non-empty, and `mode="knobs"` after zero-spill structural gains. Change one variable per submission with explicit hypothesis/family; after 3 failed repairs on one parent, pivot via `campaign_restore_parent`. `REFUTED_ON_OTHER_PARENT` may still work here; `CLOSED_REFUTED` failed on this parent; `NOISY`/`INCONCLUSIVE` are neutral. Respect `.stride()` (or `.contiguous()`), mask tails, guard `m == -inf` in online softmax, and cast `pid * stride` to `int64`.
- **Knowledge & memory**: `kb_search`/`kb_get` hold arch limits and patterns; `hw_get()` gives the measured limits of the campaign's chip (`arch="all"` lists every profile, `max_bytes` limits the reply) and `hw_record` adds to them; `recall` finds notes, episodes and past attempts of this run root and of other machines (`dataset:` sources; re-measure them here), failed `quick` tests included, by query or ID (verify against current source, and cite applied items—including `pb-`/`pair:`/`exp:`—in `evidence_refs`).

## Limits

- Never edit the adapter, baseline or campaign directory (engine seals them and voids tampered runs).
- Never special-case test inputs, cache results across calls, or put timing code inside a kernel.
- `infra` and `void` cost no budget; ask the user if they repeat.
- Only one agent submits to a campaign; helper agents may write one report file and submit nothing.

## Read when needed

After `install.sh`, `references/` holds `docs/campaign-lessons-flash-c600.md`, `docs/evaluator-hardening.md`, `examples/` and `kb/`.
