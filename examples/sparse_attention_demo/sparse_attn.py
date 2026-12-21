"""Pure-Python sparse-attention reference and intentional mutants (zero GPU/NumPy).

Demonstrates why naive ``atol=1e-2`` checks on low-scale (``scale=0.125``)
inputs miss broken kernels that ignore Q, ignore K, or return the mean of V.
"""
from __future__ import annotations

import math
import random
from typing import Any


def make_inputs(
    *,
    num_tokens: int = 8,
    dim: int = 8,
    num_blocks: int = 4,
    input_scale: float = 0.125,
    seed: int = 20260101,
) -> list[Any]:
    rng = random.Random(seed)
    q = [[rng.gauss(0.0, 1.0) * input_scale for _ in range(dim)] for _ in range(num_tokens)]
    k = [[rng.gauss(0.0, 1.0) * input_scale for _ in range(dim)] for _ in range(num_tokens)]
    v = [[rng.gauss(0.0, 1.0) * 0.25 for _ in range(dim)] for _ in range(num_tokens)]
    # Select num_blocks distinct indices per query token.
    indices = [rng.sample(range(num_tokens), min(num_blocks, num_tokens)) for _ in range(num_tokens)]
    out = [[0.0 for _ in range(dim)] for _ in range(num_tokens)]
    return [q, k, v, indices, out]


def reference_attention(args: list[Any]) -> list[list[float]]:
    q, k, v, indices, _ = args
    dim = len(q[0])
    inv_sqrt_d = 1.0 / math.sqrt(dim)
    result: list[list[float]] = []
    for t in range(len(q)):
        sel = indices[t]
        logits = [sum(q[t][d] * k[idx][d] for d in range(dim)) * inv_sqrt_d for idx in sel]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        denom = sum(exps)
        weights = [e / denom for e in exps]
        row = [sum(weights[j] * v[sel[j]][d] for j in range(len(sel))) for d in range(dim)]
        result.append(row)
    return result


def good_kernel(args: list[Any]) -> list[list[float]]:
    out = args[4]
    ref = reference_attention(args)
    for i, row in enumerate(ref):
        out[i][:] = row
    return out


def mutant_ignore_q(args: list[Any]) -> list[list[float]]:
    """Bug: replaces Q with zeros so logits depend only on K (still zero -> uniform)."""
    q, k, v, indices, out = args
    dim = len(q[0])
    for t in range(len(q)):
        sel = indices[t]
        # Ignore Q completely: score is constant 0 -> uniform weights over selected K/V.
        w = 1.0 / len(sel)
        out[t][:] = [sum(w * v[idx][d] for idx in sel) for d in range(dim)]
    return out


def mutant_ignore_k(args: list[Any]) -> list[list[float]]:
    """Bug: ignores K values and uses a fixed sum of Q entries as uniform score."""
    q, _, v, indices, out = args
    dim = len(q[0])
    for t in range(len(q)):
        sel = indices[t]
        score = sum(q[t]) * 0.01
        logits = [score for _ in sel]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        denom = sum(exps)
        weights = [e / denom for e in exps]
        out[t][:] = [sum(weights[j] * v[sel[j]][d] for j in range(len(sel))) for d in range(dim)]
    return out


def mutant_mean_v(args: list[Any]) -> list[list[float]]:
    """Bug: skips QK attention and returns the uniform mean of selected V vectors."""
    _, _, v, indices, out = args
    dim = len(v[0])
    for t in range(len(out)):
        sel = indices[t]
        inv_n = 1.0 / len(sel)
        out[t][:] = [sum(v[idx][d] for idx in sel) * inv_n for d in range(dim)]
    return out


def make_list_ops(atol: float = 1e-2, rtol: float = 1e-2) -> dict[str, Any]:
    def _clone(x: Any) -> Any:
        return [row[:] for row in x]

    def _copy(dst: Any, src: Any) -> None:
        for i in range(len(dst)):
            dst[i][:] = src[i]

    def _poison(x: Any) -> None:
        for i in range(len(x)):
            x[i][:] = [float("nan")] * len(x[i])

    def _zero(x: Any) -> None:
        for i in range(len(x)):
            x[i][:] = [0.0] * len(x[i])

    def _partial_copy(dst: Any, src: Any) -> None:
        for i in range(len(dst) // 2):
            dst[i][:] = src[i]

    def _mutate(x: Any) -> None:
        x[0][0] += 1.0

    def _equal(a: Any, b: Any) -> bool:
        if len(a) != len(b):
            return False
        for ra, rb in zip(a, b):
            if len(ra) != len(rb):
                return False
            for xa, xb in zip(ra, rb):
                if not (math.isfinite(xa) and math.isfinite(xb)):
                    return False
                if abs(xa - xb) > atol + rtol * abs(xb):
                    return False
        return True

    return {
        "clone": _clone,
        "copy": _copy,
        "poison": _poison,
        "zero": _zero,
        "partial_copy": _partial_copy,
        "mutate": _mutate,
        "identity": id,
        "exact": lambda a, b: a == b,
        "synchronize": lambda: None,
        "equal": _equal,
    }


def max_abs_error(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def v_negation_probe(
    args: list[Any],
    reference: list[list[float]],
    ops: dict[str, Any],
) -> tuple[str, Any, list[list[float]]]:
    """Exact linearity probe: negating V must negate the attention output."""
    def _negate_v() -> None:
        v = args[2]
        for i in range(len(v)):
            v[i][:] = [-x for x in v[i]]

    expected = [[-x for x in row] for row in reference]
    return ("v_negation", _negate_v, expected)
