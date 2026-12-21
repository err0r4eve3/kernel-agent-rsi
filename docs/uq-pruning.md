# Budgeted Pruning, Early Stopping & Dispatch Routing

`kernel_agent_rsi/pruning.py` and `kernel_agent_rsi/routing.py` provide optional, pure-stdlib primitives that sit **between static preflight and expensive GPU benchmarking**. They implement published statistical methods without introducing any third-party dependencies.

## 1. Feedback-Isolated Elite Archive (`EliteArchiveContext`)

When an agent iterates over kernel candidates, feeding pruned or failed attempts back into the prompt couples the generator to the pruning policy. `EliteArchiveContext` admits **only measured, compile-clean, correct candidates** that exceed the current baseline/archive threshold by `min_rel_gain`. Its `render_prompt_context()` output contains zero references to skipped or failed steps.

## 2. Conformal Risk Control (`ConformalRiskCalibrator`)

Implements monotone Conformal Risk Control (Angelopoulos et al., ICLR 2024) over an ordered threshold grid `0 .. n_grid - 1` (conservative to aggressive), where index `0` represents measure-all with zero loss.

- Each calibration task contributes a bounded loss vector in `[0, 1]`. The calibrator maintains the monotone running-max envelope across the grid.
- The largest valid index `k` satisfies `(sum_mono[k] + 1) / (m + 1) <= alpha`.
- **Cold-start floor**: because the numerator includes `+1`, unlocking any threshold beyond index `0` requires at least `m >= ceil(1 / alpha) - 1` valid calibration tasks (at `alpha = 0.10`, `m >= 9`).
- When `use_mix=True`, the calibrator computes a randomized interpolation probability between `k` and `k + 1`.
- **Assumption**: the finite-sample guarantee holds under exchangeability between calibration and deployment tasks. Distribution shift invalidates the bound.

## 3. Anytime-Valid Betting E-Process (`BettingEProcessMonitor`)

Implements fractional-Kelly predictable betting martingales (Waudby-Smith & Ramdas, JRSSB 2024) over a stream of bounded `[0, 1]` realized task losses:

- `e_alarm` tests `H0: E[loss] <= alpha` and sets `alarmed=True` once `e_alarm >= 1 / delta`.
- `e_cert` tests `H0: E[loss] >= alpha` and sets `certified=True` once `e_cert >= 1 / delta`.
- **Measurement noise**: when evaluating noisy GPU runs, offset the target level by a measured baseline noise floor: `alpha_eff = min(0.95, alpha + baseline_noise)`.

## 4. Paired Multi-Shape Early Stopping (`ShapeEarlyStopper`)

Evaluates a single candidate kernel across shared dynamic shapes using paired log-speedup differences `d_i = log_sp_candidate_i - log_sp_incumbent_i`:

- `rule="t"`: stops when `mean(d) - lambda_ * max(sd, sd_floor) / sqrt(k) < -delta`.
- `rule="bayes"`: stops when the normal posterior tail `P(mean(d) > -delta | data) < lambda_` (computed with stdlib `math.erfc`).
- Optional `incumbent_mean` veto guard prevents stopping while the candidate's running mean log-speedup meets or exceeds the incumbent mean.
- `calibrate_shape_stopper(curves, alpha, bound=1.0)` selects the most aggressive `lambda_` satisfying the monotone CRC bound `(n * mean(L_envelope[:, lambda]) + bound) / (n + 1) <= alpha`, or returns `None` to disable early stopping.

## 5. Budgeted Shape Dispatch Router (`ShapeRouter`, `fit_router`)

Maps finite nonnegative shape features (transformed with `log1p`) to one of `candidates` prevalidated equivalent kernel implementations within a fixed budget of individual timing probes:

- Default strategy `"interpolate"`: farthest-first anchor probing plus inverse-distance-weighted log-latency interpolation.
- Additional strategies: `"pair"`, `"full"`, `"project"`, and `"midpoint"`.
- Queries outside the observed bounding box return `fallback` unless `extrapolate=True` is passed explicitly.
- Fit a separate router per device, dtype, operator, and candidate set.

## References

- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). *Conformal Risk Control*. ICLR 2024.
- Waudby-Smith, I., & Ramdas, A. (2024). *Estimating means of bounded random variables by betting*. Journal of the Royal Statistical Society Series B (JRSSB).
