"""Pure-stdlib uncertainty quantification primitives for budgeted kernel search.

Provides five composable building blocks without any third-party dependency:
1. ``EliteArchiveContext``: feedback-isolated Top-K elite prompt context that
   never exposes pruned, skipped, or failed candidates to the generator.
2. ``ConformalRiskCalibrator``: monotone Conformal Risk Control (Angelopoulos
   et al., ICLR 2024) over a conservative-to-aggressive threshold grid, with
   optional randomized threshold interpolation.
3. ``BettingEProcessMonitor``: anytime-valid fractional-Kelly betting E-process
   (Waudby-Smith & Ramdas, JRSSB 2024) for live drift alarm and certification
   on bounded ``[0, 1]`` loss streams.
4. ``ShapeEarlyStopper`` / ``calibrate_shape_stopper``: paired sequential early
   stopping across shared dynamic shapes using ``t`` or ``bayes`` rules (with
   optional incumbent-mean veto guard) and monotone CRC calibration.
5. ``CandidatePruner`` protocol for plugging arbitrary scorers into the loop.

Scope & Assumptions:
- Conformal risk guarantees require exchangeability between calibration and
  deployment tasks; distribution shift invalidates the finite-sample bound.
- At risk level ``alpha``, ``(0 + 1) / (m + 1) <= alpha`` requires at least
  ``m >= ceil(1 / alpha) - 1`` valid calibration samples before any threshold
  beyond index 0 (measure-all) can unlock.
- When monitoring noisy measurements, pass an offset target
  ``alpha_eff = min(0.95, alpha + baseline_noise)`` to ``BettingEProcessMonitor``.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class CandidateStep:
    """Single kernel-optimization step record."""

    step: int
    code: str
    code_hash: str
    measured: bool
    compile_ok: bool
    correct: bool
    speedup: float


@dataclass(frozen=True)
class PruneDecision:
    """Decision returned by a ``CandidatePruner`` before running on GPU."""

    measure: bool
    score: float
    threshold: float | None
    reason: str


class CandidatePruner(Protocol):
    """Minimal pluggable pruner interface."""

    def decide(self, score: float, *, threshold: float | None = None) -> PruneDecision:
        """Return whether a candidate should be measured on GPU."""
        ...

    def observe(self, step: CandidateStep) -> None:
        """Update internal state strictly from completed measurements."""
        ...


@dataclass(frozen=True)
class CalibrationState:
    """Current threshold selection emitted by ``ConformalRiskCalibrator``."""

    k: int
    mix_prob: float
    n_cal: int
    alpha: float
    min_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "mix_prob": self.mix_prob,
            "n_cal": self.n_cal,
            "alpha": self.alpha,
            "min_samples": self.min_samples,
        }


@dataclass(frozen=True)
class MonitorState:
    """Current anytime-valid state emitted by ``BettingEProcessMonitor``."""

    n: int
    mean_loss: float
    e_alarm: float
    e_cert: float
    alarmed: bool
    certified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean_loss": self.mean_loss,
            "e_alarm": self.e_alarm,
            "e_cert": self.e_cert,
            "alarmed": self.alarmed,
            "certified": self.certified,
        }


class EliteArchiveContext:
    """Feedback-isolated Top-K archive containing only measured, improving elites.

    Skipped, pruned, compile-failed, or incorrect candidates are never admitted
    and never appear in ``render_prompt_context()``.
    """

    def __init__(
        self,
        capacity: int = 1,
        baseline_speedup: float = 1.0,
        min_rel_gain: float = 0.0,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if not math.isfinite(baseline_speedup) or baseline_speedup <= 0.0:
            raise ValueError(f"baseline_speedup must be finite and positive, got {baseline_speedup}")
        if not math.isfinite(min_rel_gain) or min_rel_gain < 0.0:
            raise ValueError(f"min_rel_gain must be finite and >= 0.0, got {min_rel_gain}")
        self.capacity = int(capacity)
        self.baseline_speedup = float(baseline_speedup)
        self.min_rel_gain = float(min_rel_gain)
        self._elites: list[CandidateStep] = []

    def would_admit(self, compile_ok: bool, correct: bool, speedup: float) -> bool:
        """Return True iff a measured candidate would enter the Top-K archive."""
        if not (compile_ok and correct):
            return False
        sp = float(speedup)
        if not math.isfinite(sp) or sp <= self.baseline_speedup * (1.0 + self.min_rel_gain):
            return False
        if len(self._elites) >= self.capacity and sp <= self._elites[-1].speedup * (1.0 + self.min_rel_gain):
            return False
        return True

    def observe(self, record: CandidateStep) -> bool:
        """Admit ``record`` only when measured, valid, and strictly above the hysteresis bar."""
        if not record.measured or not self.would_admit(record.compile_ok, record.correct, record.speedup):
            return False
        self._elites.append(record)
        self._elites.sort(key=lambda r: (r.speedup, -r.step), reverse=True)
        if len(self._elites) > self.capacity:
            self._elites = self._elites[: self.capacity]
        return True

    def best_speedup(self) -> float:
        """Top-1 measured speedup, or ``baseline_speedup`` when the archive is empty."""
        return self._elites[0].speedup if self._elites else self.baseline_speedup

    def elites(self) -> list[CandidateStep]:
        """Return a shallow copy of current elites sorted descending by speedup."""
        return list(self._elites)

    def render_prompt_context(self) -> str:
        """Render prompt context containing only measured elites (no pruned-step trace)."""
        if not self._elites:
            return f"Current baseline speedup: {self.baseline_speedup:.4f}x. Propose an improved kernel."
        blocks = [f"Best measured speedup so far: {self.best_speedup():.4f}x."]
        for idx, rec in enumerate(self._elites, start=1):
            blocks.append(f"[Elite #{idx} | speedup={rec.speedup:.4f}x]\n{rec.code}")
        return "\n\n".join(blocks)


def _monotone_envelope(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    running = 0.0
    for val in values:
        v = float(val)
        if v > running:
            running = v
        out.append(running)
    return out


class ConformalRiskCalibrator:
    """Monotone Conformal Risk Control (Angelopoulos et al., ICLR 2024).

    Calibrates over an ordered grid ``0 .. n_grid - 1`` (conservative to
    aggressive), where index ``0`` represents measure-all with zero loss.
    """

    def __init__(
        self,
        n_grid: int,
        alpha: float = 0.10,
        m0: int = 20,
        audit_prob: float = 0.10,
        use_mix: bool = True,
        seed: int = 42,
    ) -> None:
        if n_grid < 1:
            raise ValueError(f"n_grid must be >= 1, got {n_grid}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if m0 < 0:
            raise ValueError(f"m0 must be >= 0, got {m0}")
        if not (0.0 <= audit_prob <= 1.0):
            raise ValueError(f"audit_prob must be in [0, 1], got {audit_prob}")
        self.n_grid = int(n_grid)
        self.alpha = float(alpha)
        self.m0 = int(m0)
        self.audit_prob = float(audit_prob)
        self.use_mix = bool(use_mix)
        self._rng = random.Random(seed)
        self._sum_mono_losses: list[float] = [0.0] * self.n_grid
        self._m: int = 0
        self._k: int = 0
        self._mix_prob: float = 0.0

    def min_samples_for_alpha(self) -> int:
        """Minimum calibration tasks needed before index >= 1 can satisfy CRC."""
        return math.ceil(1.0 / self.alpha) - 1

    @property
    def n_cal(self) -> int:
        return self._m

    @property
    def current_k(self) -> int:
        return self._k

    @property
    def mix_prob(self) -> float:
        return self._mix_prob

    def should_measure_full(self) -> bool:
        """Data-independent cold-start and audit schedule."""
        if self._m < self.m0:
            return True
        return self._rng.random() < self.audit_prob

    def _recompute_selection(self) -> None:
        if self._m <= 0:
            self._k = 0
            self._mix_prob = 0.0
            return
        denom = float(self._m + 1)
        valid = [((s + 1.0) / denom) <= self.alpha for s in self._sum_mono_losses]
        if not valid[0]:
            self._k = 0
            self._mix_prob = 0.0
            return
        k = 0
        for idx, ok in enumerate(valid):
            if not ok:
                break
            k = idx
        self._k = k
        if self.use_mix and (k + 1) < self.n_grid:
            delta = self._sum_mono_losses[k + 1] - self._sum_mono_losses[k]
            if delta > 0.0:
                raw = (self.alpha * denom - 1.0 - self._sum_mono_losses[k]) / delta
                self._mix_prob = min(1.0 - 1e-12, max(0.0, raw))
            else:
                self._mix_prob = 0.0
        else:
            self._mix_prob = 0.0

    def state(self) -> CalibrationState:
        return CalibrationState(
            k=self._k,
            mix_prob=self._mix_prob,
            n_cal=self._m,
            alpha=self.alpha,
            min_samples=self.min_samples_for_alpha(),
        )

    def update(self, loss_vec: Sequence[float], *, include: bool = True) -> CalibrationState:
        """Ingest one full-measurement calibration loss vector in ``[0, 1]``."""
        if len(loss_vec) != self.n_grid:
            raise ValueError(f"expected loss_vec length {self.n_grid}, got {len(loss_vec)}")
        parsed: list[float] = []
        for idx, raw in enumerate(loss_vec):
            val = float(raw)
            if not math.isfinite(val) or val < -1e-12 or val > 1.0 + 1e-12:
                raise ValueError(f"loss_vec[{idx}] must lie in [0, 1], got {raw!r}")
            parsed.append(min(1.0, max(0.0, val)))
        if abs(parsed[0]) > 1e-12:
            raise ValueError(f"index 0 must be measure-all with zero loss, got {loss_vec[0]!r}")

        if include:
            mono = _monotone_envelope(parsed)
            for idx in range(self.n_grid):
                self._sum_mono_losses[idx] += mono[idx]
            self._m += 1
            self._recompute_selection()
        return self.state()

    def sample_threshold_index(self) -> int:
        """Sample next threshold index (interpolating between ``k`` and ``k + 1`` if enabled)."""
        if self.use_mix and self._mix_prob > 0.0 and (self._k + 1) < self.n_grid:
            if self._rng.random() < self._mix_prob:
                return self._k + 1
        return self._k

    def to_dict(self) -> dict[str, Any]:
        version, internal_state, gauss_next = self._rng.getstate()
        return {
            "n_grid": self.n_grid,
            "alpha": self.alpha,
            "m0": self.m0,
            "audit_prob": self.audit_prob,
            "use_mix": self.use_mix,
            "sum_mono_losses": list(self._sum_mono_losses),
            "m": self._m,
            "k": self._k,
            "mix_prob": self._mix_prob,
            "rng_state": [version, list(internal_state), gauss_next],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformalRiskCalibrator:
        obj = cls(
            n_grid=int(data["n_grid"]),
            alpha=float(data["alpha"]),
            m0=int(data["m0"]),
            audit_prob=float(data["audit_prob"]),
            use_mix=bool(data["use_mix"]),
        )
        losses = [float(x) for x in data["sum_mono_losses"]]
        if len(losses) != obj.n_grid:
            raise ValueError(f"sum_mono_losses length {len(losses)} != n_grid {obj.n_grid}")
        obj._sum_mono_losses = losses
        obj._m = int(data["m"])
        obj._k = int(data["k"])
        obj._mix_prob = float(data["mix_prob"])
        if "rng_state" in data:
            version, internal_state, gauss_next = data["rng_state"]
            obj._rng.setstate((version, tuple(internal_state), gauss_next))
        return obj


class BettingEProcessMonitor:
    """Anytime-valid fractional-Kelly betting E-process (Waudby-Smith & Ramdas, JRSSB 2024).

    Tracks two predictable nonnegative martingales over bounded ``[0, 1]`` task losses:
    - ``e_alarm`` tests ``H0: E[loss] <= alpha`` (triggers ``alarmed=True`` on drift).
    - ``e_cert`` tests ``H0: E[loss] >= alpha`` (triggers ``certified=True`` when safe).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        delta: float = 0.05,
        prior_weight: float = 1.0,
        max_bet_alarm: float = 0.5,
        max_bet_cert: float = 0.8,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if not math.isfinite(prior_weight) or prior_weight <= 0.0:
            raise ValueError(f"prior_weight must be > 0, got {prior_weight}")
        if not (0.0 < max_bet_alarm < 1.0):
            raise ValueError(f"max_bet_alarm must be in (0, 1), got {max_bet_alarm}")
        if not (0.0 < max_bet_cert < 1.0):
            raise ValueError(f"max_bet_cert must be in (0, 1), got {max_bet_cert}")
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.prior_weight = float(prior_weight)
        self.max_bet_alarm = float(max_bet_alarm)
        self.max_bet_cert = float(max_bet_cert)
        self._log_thresh = math.log(1.0 / self.delta)
        self._n: int = 0
        self._sum: float = 0.0
        self._log_e_alarm: float = 0.0
        self._log_e_cert: float = 0.0
        self._alarmed: bool = False
        self._certified: bool = False

    def state(self) -> MonitorState:
        return MonitorState(
            n=self._n,
            mean_loss=(self._sum / self._n) if self._n > 0 else 0.0,
            e_alarm=math.exp(min(self._log_e_alarm, 700.0)),
            e_cert=math.exp(min(self._log_e_cert, 700.0)),
            alarmed=self._alarmed,
            certified=self._certified,
        )

    def update(self, loss: float) -> MonitorState:
        """Consume one bounded ``[0, 1]`` realized loss and update both E-processes."""
        x = float(loss)
        if not math.isfinite(x) or x < -1e-12 or x > 1.0 + 1e-12:
            raise ValueError(f"loss must lie in [0, 1], got {loss!r}")
        x = min(1.0, max(0.0, x))

        a = self.alpha
        mu_hat = (self._sum + self.prior_weight * a) / (self._n + self.prior_weight)
        denom = max(1e-12, a * (1.0 - a))

        nu = min(self.max_bet_alarm / a, max(0.0, (mu_hat - a) / denom))
        gam = min(self.max_bet_cert / (1.0 - a), max(0.0, (a - mu_hat) / denom))

        self._log_e_alarm += math.log(max(1e-15, 1.0 + nu * (x - a)))
        self._log_e_cert += math.log(max(1e-15, 1.0 + gam * (a - x)))

        if self._log_e_alarm >= self._log_thresh:
            self._alarmed = True
        if self._log_e_cert >= self._log_thresh:
            self._certified = True

        self._n += 1
        self._sum += x
        return self.state()

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "delta": self.delta,
            "prior_weight": self.prior_weight,
            "max_bet_alarm": self.max_bet_alarm,
            "max_bet_cert": self.max_bet_cert,
            "n": self._n,
            "sum": self._sum,
            "log_e_alarm": self._log_e_alarm,
            "log_e_cert": self._log_e_cert,
            "alarmed": self._alarmed,
            "certified": self._certified,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BettingEProcessMonitor:
        obj = cls(
            alpha=float(data["alpha"]),
            delta=float(data["delta"]),
            prior_weight=float(data.get("prior_weight", 1.0)),
            max_bet_alarm=float(data.get("max_bet_alarm", 0.5)),
            max_bet_cert=float(data.get("max_bet_cert", 0.8)),
        )
        obj._n = int(data["n"])
        obj._sum = float(data["sum"])
        obj._log_e_alarm = float(data["log_e_alarm"])
        obj._log_e_cert = float(data["log_e_cert"])
        obj._alarmed = bool(data["alarmed"])
        obj._certified = bool(data["certified"])
        return obj


def _norm_sf(z: float) -> float:
    """Standard normal survival function ``P(Z > z)`` using stdlib ``math.erfc``."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


class ShapeEarlyStopper:
    """Paired sequential early stopper across shared dynamic shapes.

    Feeds paired log-speedups ``(log_sp_candidate, log_sp_incumbent)`` on each
    workload. Supports ``rule="t"`` and ``rule="bayes"`` with an optional
    ``incumbent_mean`` veto guard (refuses to stop while the candidate's
    running mean log-speedup meets or exceeds the incumbent mean).
    """

    def __init__(
        self,
        lambda_: float | None,
        *,
        k_min: int = 3,
        delta: float = 0.05,
        rule: str = "t",
        sd_floor: float = 0.10,
        prior_sd: float = 0.30,
        incumbent_mean: float | None = None,
    ) -> None:
        if rule not in ("t", "bayes"):
            raise ValueError(f"unsupported rule: {rule!r} (expected 't' or 'bayes')")
        if k_min < 2:
            raise ValueError(f"k_min must be >= 2, got {k_min}")
        if sd_floor <= 0.0 or prior_sd <= 0.0:
            raise ValueError("sd_floor and prior_sd must be > 0")
        self.lambda_ = None if lambda_ is None else float(lambda_)
        self.k_min = int(k_min)
        self.delta = float(delta)
        self.rule = rule
        self.sd_floor = float(sd_floor)
        self.prior_sd = float(prior_sd)
        self.incumbent_mean = None if incumbent_mean is None else float(incumbent_mean)
        self._diffs: list[float] = []
        self._own: list[float] = []

    def update(self, log_sp_candidate: float | None, log_sp_incumbent: float | None) -> bool:
        """Record one workload observation and return True iff remaining shapes can be skipped."""
        if log_sp_candidate is None:
            return False
        self._own.append(float(log_sp_candidate))
        if log_sp_incumbent is None:
            return False
        self._diffs.append(float(log_sp_candidate) - float(log_sp_incumbent))
        stop = self._rule_says_stop()
        if stop and self.incumbent_mean is not None:
            stop = self.incumbent_mean > (sum(self._own) / len(self._own))
        return stop

    def _rule_says_stop(self) -> bool:
        k = len(self._diffs)
        if self.lambda_ is None or k < self.k_min:
            return False
        mean_d = sum(self._diffs) / k
        sd = statistics.stdev(self._diffs)
        if self.rule == "t":
            if self.lambda_ == -math.inf:
                return False
            return (mean_d - self.lambda_ * max(self.sd_floor, sd) / math.sqrt(k)) < -self.delta
        eff_sd = max(self.sd_floor, sd)
        prec = (1.0 / (self.prior_sd ** 2)) + (k / (eff_sd ** 2))
        post_mean = (k * mean_d / (eff_sd ** 2)) / prec
        post_sd = math.sqrt(1.0 / prec)
        p_gt = _norm_sf((-self.delta - post_mean) / post_sd)
        return p_gt < self.lambda_


def calibrate_shape_stopper(
    curves: Mapping[float, Sequence[float]] | tuple[Sequence[float], Sequence[Sequence[float]]],
    alpha: float,
    *,
    bound: float = 1.0,
) -> float | None:
    """Select the most aggressive threshold ``lambda`` whose CRC miss-rate bound is ``<= alpha``.

    ``curves`` maps ascending ``lambda`` (conservative -> aggressive) to per-definition
    miss rates in ``[0, 1]``, or is a ``(lambdas, loss_matrix[n_def][n_lambda])`` tuple.
    Returns ``None`` when early stopping must remain disabled.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if bound <= 0.0:
        raise ValueError(f"bound must be > 0, got {bound}")

    if isinstance(curves, Mapping):
        if not curves:
            raise ValueError("curves must be nonempty")
        lambdas = sorted(float(k) for k in curves.keys())
        cols = [[float(x) for x in curves[k]] for k in sorted(curves.keys())]
        n_def = len(cols[0])
        if n_def == 0 or any(len(c) != n_def for c in cols):
            raise ValueError("all curves must share the same positive length")
        matrix = [[cols[j][i] for j in range(len(lambdas))] for i in range(n_def)]
    else:
        raw_lams, raw_mat = curves
        order = sorted(range(len(raw_lams)), key=lambda idx: float(raw_lams[idx]))
        if not order:
            raise ValueError("lambdas must be nonempty")
        lambdas = [float(raw_lams[idx]) for idx in order]
        matrix = [[float(row[idx]) for idx in order] for row in raw_mat]
        if not matrix:
            raise ValueError("loss matrix must be nonempty")

    for i, row in enumerate(matrix):
        if len(row) != len(lambdas):
            raise ValueError(f"row {i} length {len(row)} != len(lambdas) {len(lambdas)}")
        for val in row:
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(f"loss entries must be finite and in [0, 1], got {val!r}")

    n_def = len(matrix)
    envelopes = [_monotone_envelope(row) for row in matrix]
    best: float | None = None
    for j, lam in enumerate(lambdas):
        mean_loss = sum(env[j] for env in envelopes) / n_def
        if ((n_def * mean_loss) + bound) / (n_def + 1) > alpha:
            break
        best = lam
    return best
