---
name: kernel-agent-rsi
description: Optimize a GPU kernel in a measured campaign. Use when asked to make a CUDA, HIP, MACA or Triton kernel faster, to continue a kernel campaign, or to judge whether a kernel change is a real gain. The engine picks parents, checks correctness, times kernels and keeps the ledger; you write the kernels.
---

# Kernel optimization campaigns

You write kernels. The engine judges them and remembers every result. Only numbers from the engine count.

## Eight operations

Use the MCP tools. Without MCP, `kernel-agent-rsi campaign start|next|submit|restore-parent|sweep|result|finish|friction` does the same in a shell. Under `campaign run` the launcher starts and finishes the campaign, so `campaign_start` and `campaign_finish` are off.

1. `campaign_start` locks baseline, adapter, hardware `arch`, cases and budget, returning first-screen `t0_redlines`. Skip when a campaign is active.
2. `campaign_next` returns parent source, suggested direction, input stats, `recommended_kb_cards`, failed directions, budget and `parent.profile`. Call it **once per session** (or when switching branches); subsequent `campaign_submit` replies include inline `next_state` (`parent_id`, `lagging_cases`, `complementary_win_cases`, `synthesis_headroom_pct`).
3. `campaign_submit` takes the working kernel file (`path`), the `parent` it was edited from and a `purpose`. Pass the change inline as `edits=[{search, replace}]` or `patch`; a rewritten whole file is rejected unless the parent is `root`:
   - `ablate`: removes one stage in 4 alternating pairs with its parent (`max_gain_pct` = ceiling; on `DCE_SUSPECTED`, keep outputs alive and re-run). First 12 are free.
   - `quick`: fast check + pure-kernel `gpu_event_us` timing, 4-bucket `SOL%`, compile stats (`n_regs`, `n_spills`, `shared_bytes`) and corner checks.
   - `score`: full all-shape `geomean` judgement. Promoting a `quick`-passed hash costs **0** extra `max_submissions` quota. Only a scored kernel can win.
4. `campaign_sweep` runs zero-LLM hyperparameter sweeps (`BLOCK_*`, `num_warps`, `num_stages`, `maxnreg`) and/or synthesizes a T0-clean per-bucket static router across verified specialists.
5. `campaign_result` waits up to 90s while state is `queued` or `running`.
6. `campaign_finish` prunes regressing edits (`pruned_from`), re-tests the champion with fresh inputs (`confirm` costs 0 quota) and closes the campaign. Report this gain and no other.
7. `campaign_restore_parent` puts the best parent, `root` or a scored candidate back into the working file before you change direction (free).
8. `campaign_friction` logs a workflow defect once with evidence (free); own kernel bugs do not belong here.

## How to work

- **Fast loop & on-demand tools**: screen and auto-promote in one call via `campaign_submit(..., purpose="quick", auto_promote=true, wait_seconds=90)` (CLI: `campaign submit --purpose quick --auto-promote --wait`), then read inline `next_state`. Prefer surgical `Edit` patches over full rewrites, and call `kb_get`, `profile_analyze`/`diag_resource_diff`, `ablate` or `campaign_sweep` on demand. `weighted_sol_pct` is progress vs eager (`50%` = baseline); check `physical_roofline_pct` and `launch_bound` instead. When `launch_bound` is true, precompute shape tuples in `__init__`, return untouched slices via `.view(...)` and launch via standard `kernel[grid](...)`.
- **Hardware-agnostic discipline**: respect `hardware_facts` (do not force `evict_first` below L2 size, never mix foreign inline assembly; fetch target-arch rules via `kb_search`/`kb_get`). Prefer 1D row-major tiles for bandwidth-bound ops, zero masked lanes before variance squaring, slice valid window blocks dynamically, avoid multi-segment residual splits unless single-segment fails tolerance, and keep short-row reductions inside one wave.
- **Monotonic top-k + softmax**: select `group-max` and `top-k` on raw pre-`exp` `fp32` logits with lowest-index tie-break before `tl.exp2((x - row_max) * LOG2E) / row_sum`.
- **Eliminate per-shape regressions**: run `campaign_sweep(mode="synthesize", promote=true)` when `regressed_cases` is non-empty, and `mode="knobs"` to tune launch params.
- Change one variable per submission with an explicit hypothesis and family. After three failed repairs on one parent, pivot approach.
- `REFUTED_ON_OTHER_PARENT` may still work on the current parent; `CLOSED_REFUTED` failed on this one. `NOISY`/`INCONCLUSIVE` are neither gain nor failure (`paired_procs` raises ABBA pair count `n_pairs`).
- Measure hotspots before guessing: use `profile_analyze` / vendor counters when installed, or static compiler resource reports + local cycle-timer scratch probes (never submitted) when PMU tools are absent.
- Respect `.stride()` (or `.contiguous()`), mask tails, guard `m == -inf` in online softmax, and cast `pid * stride` offsets to `int64`.
- `kb_search` / `kb_get` hold hardware limits and patterns; `hw_get(arch=...)` reads device specs and `hw_record` persists measured cliffs/metrics with provenance; `recall` finds earlier results by family or submission ID (check them against the current source, and cite what you apply, also the `pb-`/`pair:`/`exp:` items of `prior_experience`, in `evidence_refs`: only cited or opened items are scored); `diag_resource_diff` and `diag_ptxas` read compiler logs, `diag_ir` reads lowered IR.

## Limits

- Never edit the adapter, baseline or campaign directory (engine seals them and voids tampered runs).
- Never special-case test inputs, cache results across calls, or put timing code inside a kernel.
- `infra` and `void` cost no budget; ask the user if they repeat.
- Only one agent submits to a campaign; helper agents may write one report file and submit nothing.

## Read when needed

After `install.sh`, `references/` holds `docs/campaign-lessons-flash-c600.md`, `docs/evaluator-hardening.md`, `examples/` and `kb/`.
