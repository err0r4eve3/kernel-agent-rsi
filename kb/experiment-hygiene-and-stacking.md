---
id: experiment-hygiene-and-stacking
title: Discipline — Direct Baseline Stacking, Error-Ratio Gate, Sample Size & Host Idle
backend: generic
tags: [stacking, baseline, error-ratio, sample-size, bimodal, host-idle, single-variable, hygiene]
card_type: doc
status: validated
verified: 2026-12-26
---

# Direct Baseline Stacking, Error-Ratio Gate, Sample Size & Host Idle

Operational rules to eliminate false gains, wasted turns, and self-inflicted job kills:

- **Direct-vs-baseline stacking validation**: Cross-run drift can exceed small per-step wins; summing 6 sequential pairwise deltas once overestimated real combined gain by ~5x. Use single-step A/B only for direction. For combined builds, compose one local delta at a time, drop any component that fails to reproduce on the full operator, and verify the stacked build directly against the fixed baseline in both orders plus an A/A control.
- **Relative error-ratio gate (`cand_err / ctrl_err`)**: Passing `max_abs < atol` is not enough. A buggy kernel that skipped half its `Q` reads stayed inside tolerance while inflating error 27x relative to control. Check both `cand_err / ctrl_err` and the physical byte floor on every passing candidate.
- **Never bundle two hypotheses in one candidate**: Bundling higher-precision intermediate math with an extra redundant pass once caused multiple rounds to falsely conclude that deleting the redundant pass broke accuracy. Change one variable per candidate.
- **Right-size sample count & stratify bimodal noise**: For micro-edits with expected gain `< 2%`, start directly at `>= 8` pairs instead of spending a 4-pair `INCONCLUSIVE` round first. When target latency exhibits fast/slow bimodal regimes or time-of-day drift, compare only interleaved runs in the same time window and inspect the fast-mode stratum separately.
- **Host-idle & reconnect safety**: Never judge a host idle solely from GPU utilization = 0% (`mx-smi` / `nvidia-smi`): heavy compiles run at 0% GPU and trigger OOM kills. Guard every slot with `flock` plus host memory and runnable-process checks. Reconnect remote job watchers until artifacts finish collecting before releasing the next job. Keep deduplication indices in sync whenever trimming candidate tables, and update every scheduled task/config whenever compliance or parent rules change.
