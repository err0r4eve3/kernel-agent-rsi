"""Budgeted dispatch router among prevalidated equivalent kernel implementations.

Features are finite, nonnegative, and caller-defined (e.g. batch size, sequence
length, head dim). Fit separately for each device, dtype, operator, and
candidate set. The ``fallback`` candidate must support the entire domain.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite, log, log1p
from typing import Callable, Sequence


def _transform_point(row: Sequence[float]) -> tuple[float, ...]:
    if len(row) == 0 or any(not isfinite(v) or v < 0 for v in row):
        raise ValueError("expected nonempty finite nonnegative features")
    return tuple(map(log1p, row))


def _idw_blend(
    point: tuple[float, ...],
    sites: Sequence[tuple[float, ...]],
    scores: Sequence[tuple[float, ...]],
) -> tuple[float, ...]:
    distances = [dist(point, s) for s in sites]
    if 0.0 in distances:
        return scores[distances.index(0.0)]
    scale = min(distances)
    weights = [(scale / d) ** 2 for d in distances]
    total = sum(weights)
    return tuple(sum(w * v for w, v in zip(weights, col)) / total for col in zip(*scores))


@dataclass(frozen=True)
class ShapeRouter:
    """Immutable dispatch router mapping shape features to a candidate index."""

    sites: tuple[tuple[float, ...], ...]
    winners: tuple[int, ...]
    probes: tuple[tuple[int, int], ...]
    fallback: int
    bounds: tuple[tuple[float, float], ...]
    scores: tuple[tuple[float, ...], ...] = ()

    def compile_table(self, domain: Sequence[Sequence[float]]) -> dict[tuple[float, ...], int]:
        """Precompute a lookup table over known shapes (extrapolating at edges)."""
        return {tuple(row): self.select(row, extrapolate=True) for row in domain}

    def select(self, features: Sequence[float], *, extrapolate: bool = False) -> int:
        """Select a candidate implementation index for ``features``."""
        point = _transform_point(features)
        if len(point) != len(self.bounds):
            raise ValueError("feature dimension mismatch")
        if not extrapolate and any(v < lo or v > hi for v, (lo, hi) in zip(point, self.bounds)):
            return self.fallback
        if self.scores:
            blended = _idw_blend(point, self.sites, self.scores)
            return min(range(len(blended)), key=blended.__getitem__)
        return self.winners[min(range(len(self.sites)), key=lambda i: dist(point, self.sites[i]))]


def fit_router(
    features: Sequence[Sequence[float]],
    candidates: int,
    measure: Callable[[int, int], float],
    budget: int,
    *,
    fallback: int = 0,
    strategy: str = "interpolate",
) -> ShapeRouter:
    """Fit a ``ShapeRouter`` within a fixed budget of individual kernel timings.

    Args:
      features: Distinct, equal-dimensional nonnegative feature rows.
      candidates: Number of prevalidated equivalent implementations.
      measure: ``measure(point_index, candidate_index) -> positive latency``.
      budget: Maximum number of individual timing calls (must be ``>= candidates``).
      fallback: Candidate index supporting the entire domain.
      strategy: ``"interpolate"`` (default: farthest-first + inverse-distance
        weighted log-latency interpolation), ``"pair"``, ``"full"``,
        ``"project"``, or ``"midpoint"``.
    """
    if strategy not in ("interpolate", "pair", "full", "project", "midpoint"):
        raise ValueError(f"unknown strategy: {strategy!r}")
    full_rows = strategy == "full"
    midpoint = strategy == "midpoint"
    projected = strategy in ("project", "midpoint")
    if any(type(i) is not int for i in (candidates, budget, fallback)):
        raise TypeError("candidates, budget, and fallback must be integers")
    if not 0 <= fallback < candidates or budget < candidates:
        raise ValueError("need a valid fallback and budget >= candidates")
    x = [_transform_point(row) for row in features]
    if not x or len(set(x)) != len(x) or len({len(p) for p in x}) != 1:
        raise ValueError("need distinct, equal-dimensional feature rows")
    bounds = tuple((min(col), max(col)) for col in zip(*x))
    rows: dict[int, dict[int, float]] = {}
    win: dict[int, int] = {}
    trace: list[tuple[int, int]] = []
    pending = list(range(len(x)))

    def probe(i: int, arms: Sequence[int]) -> None:
        costs: dict[int, float] = {}
        for a in arms:
            t = measure(i, a)
            if not isfinite(t) or t <= 0:
                raise ValueError(f"invalid measured latency: {t!r}")
            costs[a] = log(t)
            trace.append((i, a))
        rows[i] = costs
        win[i] = min(costs, key=costs.__getitem__)
        pending.remove(i)

    def distance(i: int, j: int) -> float:
        return dist(x[i], x[j])

    probe(min(pending, key=lambda i: sum(x[i])), range(candidates))
    anchors_limit = budget // candidates if strategy == "interpolate" else 3
    while pending and len(rows) < anchors_limit and len(trace) + candidates <= budget:
        probe(max(pending, key=lambda i: min(distance(i, j) for j in rows)), range(candidates))

    if strategy == "interpolate":
        scores = tuple(tuple(costs[a] for a in range(candidates)) for costs in rows.values())
        return ShapeRouter(
            tuple(x[i] for i in rows),
            tuple(win.values()),
            tuple(trace),
            fallback,
            bounds,
            scores,
        )

    while pending and budget - len(trace) >= (candidates if full_rows else 2):
        if projected and len(set(win.values())) == 1:
            if budget - len(trace) < candidates:
                break
            probe(max(pending, key=lambda i: min(distance(i, j) for j in rows)), range(candidates))
            continue
        cells: dict[int, list[int]] = {j: [] for j in rows}
        for i in pending:
            cells[min(rows, key=lambda j: distance(i, j))].append(i)
        best = None
        for j, cell in cells.items():
            a = win[j]
            for k in rows:
                b = win[k]
                if a == b or b not in rows[j] or a not in rows[k]:
                    continue
                left = rows[j][b] - rows[j][a]
                right = rows[k][a] - rows[k][b]
                if left + right == 0:
                    continue
                for i in cell:
                    u, v = distance(i, j), distance(i, k)
                    weight = 1.0 - abs(u / (u + v) - left / (left + right))
                    score = u / (u + v) if midpoint else len(cell) * right * weight * u / (u + v)
                    if best is None or score > best[0]:
                        best = (score, i, a, b)
        if best is None or best[0] <= 0:
            break
        _, i, a, b = best
        probe(i, range(candidates) if full_rows else (a, b))

    sites = tuple(x[i] for i in rows)
    if not projected:
        return ShapeRouter(sites, tuple(win.values()), tuple(trace), fallback, bounds)

    full = [i for i in rows if len(rows[i]) == candidates]
    anchors = [x[i] for i in full]

    def centered(costs: dict[int, float]) -> tuple[float, ...]:
        center = sum(costs.values()) / len(costs)
        return tuple(costs[a] - center for a in range(candidates))

    dense = [centered(rows[i]) for i in full]
    proj_scores: list[tuple[float, ...]] = []
    for i, costs in rows.items():
        if len(costs) == candidates:
            proj_scores.append(centered(costs))
            continue
        z = list(_idw_blend(x[i], anchors, dense))
        a, b = costs
        delta = ((costs[a] - costs[b]) - (z[a] - z[b])) / 2.0
        z[a] += delta
        z[b] -= delta
        proj_scores.append(tuple(z))
    winners = tuple(min(range(candidates), key=r.__getitem__) for r in proj_scores)
    return ShapeRouter(sites, winners, tuple(trace), fallback, bounds, tuple(proj_scores))
