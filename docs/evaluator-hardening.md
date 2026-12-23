# Evaluator Hardening & Incident Lessons

LLM-generated kernels can pass default test suites while skipping required computation:

- **Sakana AI CUDA Engineer** (2025): reported speedups inflated by skipped/faulty verification checks.
- **KernelBench-Verified** (arXiv:2607.16241): adding hidden tests and fixing baselines dropped the best model's geometric-mean speedup from 1.43x to 0.88x.
- **Darwin Gödel Machine** (arXiv:2505.22954): a self-modification removed a hallucination marker, causing the evaluator to report false success.
- **Mutation analysis for GPU oracles** (arXiv:2609.22220) and **robust-kbench** (arXiv:2509.14279): validate the checker itself, not just the candidate kernel.
- **AMD GEAK** (arXiv:2507.23194) and **AlphaEvolve** (2025): separate correctness gates from performance loops and feed structured error traces back with bounded retries.

## 7 Real Evaluator-Tightening Incidents

In the reference sparse-attention optimization campaign (2,314 mechanism experiments, 295 gains / 12.7%, 23 evaluator-hardening commits across 7 scripts, 643 us -> 231 us / 2.8x across 14 shapes), each evaluator upgrade traced directly to a real failure mode:

| Incident | Failure Observed | Hardening Added | Harness Module |
|---|---|---|---|
| Wrong route / builder hit | Candidate compiled cleanly but target case used an unchanged code path | Check native `.text`/binary signature before timing; reject missing/blank signatures and halt if identical unless declared unchanged | `adapter/gpu_exec*.go`, `verdict.rs` |
| Scale-0.125 mutant bypass | Three broken kernels (ignore Q, ignore K, mean V) scored max abs error ~0.0027 (< `atol=1e-2`) at `scale=0.125`, vs ~2.39 at `scale=1.0` | Multi-scale probes + `NaN` poison + same-address rewrite + two-sided Variant Zoo audit (342-item qualification gate) | `oracle.rs` |
| Half-Q skipped read | A candidate dropped half of its Q reads and ran unrealistically fast | Flag any latency faster than physical launch + byte-transfer lower bound (`SUSPICIOUS_TOO_FAST`) | `oracle.rs` (`byte_floor_check`) |
| Pooled-variance misread | A clear regression was mislabeled as noise | Switch to per-pair difference `100*(1 - cand/ctrl)` with explicit 7-state verdict engine | `verdict.rs` |
| External GPU load during timing | Background GPU activity skewed paired timings | Record per-process physical GPU utilization before and after each timing run; reject non-zero as `CHECK_MEASUREMENT` | `adapter/monitor.go`, `verdict.rs` |
| Flush label mismatch | Cold-timing label did not prove actual L2 flushes ran | Record and verify `pre_call_flushes == samples` and exact `flush_bytes`; forbid silent sample-count fabrication | `adapter/gpu_exec*.go`, `verdict.rs` |
| Same-source variance drift | Running identical code against itself occasionally drifted past threshold | Run A/A sanity check; drift beyond margin forces `CHECK_MEASUREMENT` | `verdict.rs` |

## 15 Workflow Write-Back Lessons (by Enforcement Tier)

Every recurring failure was promoted to the highest tier that can enforce it:

**Tier 1 — Runtime Guard / Hook / Config**
1. Stop wasting startup context on unused tool definitions; scope tools per project.
2. Cap `NOTES.md` at 40 lines and track status outside chat transcripts.
3. Block writes outside the project directory or scratch space.
4. Apply the enforcement ladder: once the same error recurs twice, move it from prose to code.

**Tier 2 — Script / Lint / Automated Gate**
5. Screen candidates with cheap isolated benchmarks before running full qualification suites.
6. Run blind/multi-sample checks with anchors instead of trusting a single noisy reading.
7. Lint experiment specs and ledgers (`ledger-lint`) before accepting new rows.
8. Gate every rule or evaluator change behind a regression suite with rollback.

**Tier 3 — Discipline / Prose Protocol**
9. Trim global instructions to concise, non-contradictory rules.
10. Change one variable per candidate; revert cleanly when it fails.
11. Keep one writer per GPU, source tree, and ledger (multi-agent pile-ups burned ~155M tokens for zero kernels).
12. Keep skill descriptions short and choose verification depth by risk.
13. Pick targets strictly from measured bottlenecks, not intuition.
14. Count only end-to-end call latency, never isolated micro-op counts (reducing MMA ops once slowed the full call by 1.35%).
15. Review by blast radius, capped at 3 review-fix rounds.

## Hard Rule for Evaluator Changes

Evaluator changes may only **preserve or tighten** correctness and measurement criteria. Any change that relaxes a threshold, skips a check, or widens an exemption requires explicit human approval and a recorded reason.

## Additional Guardrails from Campaign Retrospectives

See [campaign-lessons-flash-c600.md](campaign-lessons-flash-c600.md) for the full C500-to-C600 FlashMLA/DSA lessons digest and external toolchain matrix. Three high-frequency checks beyond the 7 incidents above:

- **Relative error-ratio check (`cand_err / ctrl_err`)**: Passing `max_abs < atol` is insufficient; flag candidates whose error jumps sharply relative to control (e.g. 27x on a half-Q skipped-read bug).
- **Day-0 3-anchor local proxy calibration**: Validate every local timing proxy against at least 3 known target-environment pairwise deltas before using it to filter candidates.
- **Final MIR canonical no-op gate**: Reject source edits or compiler flags that normalize to a byte-identical final machine instruction sequence before spending GPU time.

## External Harness Timing & Cross-Vendor Guardrails

Read-only audit of the external RX 7900 XTX (`winHome` WSL2 `Ubuntu-UQ`) Python harnesses on 2026-12-23 confirmed the following boundaries:

- **`fast_dev_eval.py` (development-only smoke evaluator)**: runs `flush_buf.zero_()` (default 256 MB) + `torch.cuda.synchronize()` + `e0.record()` + `fn(**inputs)` + `e1.record()` + `e1.synchronize()` inside each timed iteration; uses a single seed/input dict per shape, sequential `ref` then `cand` (no AB/BA interleaving), and no input-mutation or `torch.equal` bitwise determinism check. Keep it strictly for rapid dev checks; never promote candidates from it.
- **`karsi_official_adapter.py` (official adapter)**: already alternates 2 distinct inputs (`inputs_a`/`inputs_b`), checks input mutation (`checksum`), emits dual-input `expected_b`/`output_b` oracle JSON, and uses only the default stream. Inside `_bench_one`, `_SYNC()` + `_EV_SYNC(e1)` remain inside the per-iter loop: in `cold` mode this guards against post-`hipMemsetAsync` event ordering bugs on WSL2/RDNA3, but in `warm` mode (no flush) per-iter sync introduces avoidable CPU-GPU launch bubbles on microsecond (<15 us) kernels.

Checklist for external Fast/Full leaf harnesses:
1. **Batch timing in `warm` mode**: remove per-iteration `synchronize()` between `record()` calls; keep only post-warmup and post-loop syncs. In `cold` mode, verify `hipEventElapsedTime` against profiler timestamps before removing any post-flush barrier.
2. **Low-overhead anti-hack checks**: rotate 2-3 distinct `rand_mix` input slots (defeats pointer and fingerprint caching), randomize warmup count (e.g. 2-4 instead of fixed 3), run a double same-input `torch.equal(out1, out2)` bitwise determinism check (catches LDS overflow garbage), and spot-check at least one timed-loop output against the corresponding slot reference.
3. **Fast-eval throughput**: order 3 sentinel shapes (`min`, `median`, `max`) first to early-stop obvious regressions, and reuse a single non-blocking stream with zero background waiting streams.
4. **MACA pre-kernel L2 flush lock**: explicitly set the runtime L2-flush env mode so `warm` Fast Eval keeps L2 hot while `cold` Full Eval flushes deterministically; calibrate flush bytes to the locally probed L2 size (2-4x L2).
