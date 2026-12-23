"""Deterministic seed offsets, corner bucket layouts, conservation checks, and
fp32/algebraic reference helpers for external Python adapters (kernel-agent-rsi).

Kept importable without a GPU or PyTorch so unit tests can audit seed collision freedom,
bucket distributions, and routing conservation on any host.
"""
import hashlib
import os
import random

DEFAULT_QUERY_B_SEED_OFFSET = 7919
DEFAULT_CONFIRM_SEED_OFFSET = 1000003
DEFAULT_REPLAY_SEED_OFFSET = 15485863


def query_b_seed_offset() -> int:
    return int(os.environ.get("KARSI_QUERY_B_SEED_OFFSET", str(DEFAULT_QUERY_B_SEED_OFFSET)))


def confirm_seed_offset() -> int:
    return int(os.environ.get("KARSI_CONFIRM_SEED_OFFSET", str(DEFAULT_CONFIRM_SEED_OFFSET)))


def replay_seed_offset() -> int:
    return int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", str(DEFAULT_REPLAY_SEED_OFFSET)))


def derive_case_seeds(base_seed: int, case_id: int) -> dict:
    """Return disjoint per-slot seeds for one (base_seed, case_id) evaluation."""
    qb = query_b_seed_offset()
    rep = replay_seed_offset()
    s_a = int(base_seed) + int(case_id)
    return {
        "A": s_a,
        "B": s_a + qb,
        "corner": s_a + 2 * qb + 17,
        "replay": s_a + rep,
    }


def build_corner_bucket_counts(num_buckets: int, total_budget: int, block_m: int = 64, seed: int = 20260101) -> list:
    """Build a deterministic bucket-count vector of length ``num_buckets`` within ``total_budget``
    that always exercises sparse/routed boundary bugs (arXiv:2612.16993 b5-b7):

    * final bucket is strictly non-empty (``counts[-1] >= 1``);
    * when ``num_buckets >= 3`` and ``total_budget >= 2``, at least one empty bucket (``0``)
      and at least one single-row bucket (``1``) coexist;
    * includes ``eff_block - 1``, ``eff_block``, and ``eff_block + 1`` non-divisible tail blocks
      whenever ``num_buckets >= 5`` and ``total_budget`` allows.
    """
    if num_buckets <= 0:
        raise ValueError(f"num_buckets must be > 0, got {num_buckets}")
    if total_budget <= 0:
        raise ValueError(f"total_budget must be > 0, got {total_budget}")
    if num_buckets == 1:
        tgt = block_m + 1 if total_budget >= block_m + 1 else total_budget
        return [max(1, tgt)]

    rng = random.Random(int(seed) ^ (num_buckets * 2654435761))
    # Scale effective tile size if the pool budget cannot hold 3 full tiles + sentinel rows.
    eff_block = max(2, int(block_m))
    if num_buckets >= 5 and total_budget < 3 * eff_block + 2:
        eff_block = max(2, (total_budget - 2) // 3)

    counts = [0] * num_buckets
    rem = total_budget

    # 1. Final bucket MUST be a non-empty 1-row sentinel (`counts[-1] == 1`) so an off-by-one shift
    #    at the last bucket boundary (b5) or omitted final bucket (b7) collapses 100% of that bucket's
    #    output even on per-bucket reduction operators (such as Paged MLA / segmented CSR reductions),
    #    while simultaneously satisfying the single-row bucket requirement.
    counts[-1] = 1
    rem -= 1

    interior = list(range(num_buckets - 1))
    rng.shuffle(interior)
    cursor = 0

    # 2. Reserve one explicit empty bucket (0) and another single-row bucket (1) when budget permits.
    if cursor < len(interior):
        counts[interior[cursor]] = 0
        cursor += 1
    if num_buckets >= 6 and cursor < len(interior) and rem >= 3 * eff_block + 1:
        counts[interior[cursor]] = 1
        rem -= 1
        cursor += 1

    # 3. Inject eff_block - 1, eff_block, and eff_block + 1 non-divisible / exact tile boundaries.
    for m in (eff_block - 1, eff_block, eff_block + 1):
        if cursor < len(interior) and rem >= m and m > 0:
            counts[interior[cursor]] = m
            rem -= m
            cursor += 1

    # 4. Distribute a deterministic skewed tail across remaining interior slots within budget.
    while cursor < len(interior) and rem > 0:
        idx = interior[cursor]
        cursor += 1
        cap = min(rem, max(1, eff_block + (rng.randint(0, eff_block))))
        take = rng.randint(0, cap)
        counts[idx] = take
        rem -= take

    return counts


def counts_to_offsets(counts: list) -> list:
    offsets = [0]
    acc = 0
    for c in counts:
        if c < 0:
            raise ValueError(f"negative bucket count {c}")
        acc += int(c)
        offsets.append(acc)
    return offsets


def verify_bucket_conservation(offsets: list, expected_counts: list, total_rows=None):
    """Token-reservation and CSR conservation check (arXiv:2612.16993 Lemma 6 / §3.2).

    Returns ``None`` when valid, or an explanatory error string when violated.
    """
    if len(offsets) != len(expected_counts) + 1:
        return f"bucket_conservation: len(offsets)={len(offsets)} != len(counts)+1={len(expected_counts)+1}"
    if offsets[0] != 0:
        return f"bucket_conservation: offsets[0]={offsets[0]} != 0"
    want_total = sum(int(c) for c in expected_counts) if total_rows is None else int(total_rows)
    for e, want_c in enumerate(expected_counts):
        lo, hi = int(offsets[e]), int(offsets[e + 1])
        if hi < lo:
            return f"bucket_conservation: non-monotone offsets[{e}..{e+1}] = [{lo}, {hi}]"
        if hi - lo != int(want_c):
            return f"bucket_conservation: bucket {e} width {hi - lo} != routed count {int(want_c)} (offsets[{e}..{e+1}]=[{lo},{hi}])"
    if int(offsets[-1]) != want_total:
        return f"bucket_conservation: final offset {offsets[-1]} != total_rows {want_total}"
    return None


def seed_input_digest(seed: int, case_id: int, slot: str) -> str:
    h = hashlib.sha256(f"{seed}:{case_id}:{slot}".encode()).hexdigest()
    return h
