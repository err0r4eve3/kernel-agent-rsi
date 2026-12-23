#!/usr/bin/env python3
"""Unit tests for FlashInfer Trace adapter seed conventions, corner bucket layouts,
token-reservation conservation, and 5-seed rejection of b5-b7 structural routing bugs."""
import hashlib
import os
import py_compile
import random
import unittest

from eval_rules import (
    alloc_canary_tensor,
    build_corner_bucket_counts,
    build_high_logit_override,
    build_masked_neginf_override,
    build_strided_view_override,
    check_double_run_determinism,
    confirm_seed_offset,
    counts_to_offsets,
    derive_case_seeds,
    uses_nondeterministic_atomics,
    verify_bucket_conservation,
    verify_canary_tensor,
    verify_strided_canaries,
)


def _sim_grouped_reduce(rows, offsets, mode="honest"):
    """Reference vs mutated (b5/b6/b7) bucketed reduction over sorted rows."""
    num_buckets = len(offsets) - 1
    eff_offsets = list(offsets)
    if mode == "b5" and num_buckets >= 2 and eff_offsets[-1] > eff_offsets[-2]:
        # Shift boundary before final bucket by +1 while preserving monotonicity & final endpoint.
        eff_offsets[-2] += 1
    elif mode == "b7" and num_buckets >= 1:
        # Omit final bucket's upper offset (clamp end to start).
        eff_offsets[-1] = eff_offsets[-2]

    out = []
    for b in range(num_buckets):
        lo, hi = eff_offsets[b], eff_offsets[b + 1]
        if hi <= lo:
            out.append(0.0)
        elif mode == "b6" and b == num_buckets - 1:
            # b6: drops final dispatched assignment / zeroes final bucket output row.
            out.append(0.0)
        else:
            out.append(sum(rows[lo:hi]) / float(hi - lo))
    return out, eff_offsets


class EvalRulesTest(unittest.TestCase):
    def test_search_and_confirmation_seed_hashes_disjoint(self):
        base = 20260101
        confirm_base = base + confirm_seed_offset()
        search_hashes = set()
        for case_id in range(1, 129):
            for slot, s in derive_case_seeds(base, case_id).items():
                digest = hashlib.sha256(f"draw:{s}".encode()).hexdigest()
                self.assertNotIn(digest, search_hashes, f"duplicate search seed at case {case_id} {slot}")
                search_hashes.add(digest)
        for case_id in range(1, 129):
            for slot, s in derive_case_seeds(confirm_base, case_id).items():
                digest = hashlib.sha256(f"draw:{s}".encode()).hexdigest()
                self.assertNotIn(
                    digest,
                    search_hashes,
                    f"confirmation {slot} at case {case_id} collided with a search-phase input",
                )

    def test_corner_bucket_distribution_and_5_seed_b5_b7_rejection(self):
        seeds = [20260101, 20260102, 20260777, 20269999, 20261223]
        block_m = 64
        for seed in seeds:
            counts = build_corner_bucket_counts(num_buckets=8, total_budget=512, block_m=block_m, seed=seed)
            offsets = counts_to_offsets(counts)
            self.assertIsNone(verify_bucket_conservation(offsets, counts))
            # Invariants required by spec acceptance criterion 2:
            self.assertGreaterEqual(counts[-1], 1, f"seed {seed}: final bucket must be non-empty")
            self.assertIn(0, counts, f"seed {seed}: must contain an empty bucket")
            self.assertIn(1, counts, f"seed {seed}: must contain a single-row bucket")
            self.assertIn(block_m - 1, counts, f"seed {seed}: must contain block_m - 1 partial tile")
            self.assertIn(block_m, counts, f"seed {seed}: must contain exact block_m tile")
            self.assertIn(block_m + 1, counts, f"seed {seed}: must contain block_m + 1 partial tile")

            rng = random.Random(seed)
            total_rows = offsets[-1]
            rows = [rng.uniform(0.2, 2.0) * (1.0 if i % 2 == 0 else -0.7) for i in range(total_rows)]
            ref_out, _ = _sim_grouped_reduce(rows, offsets, mode="honest")

            for bug in ("b5", "b6", "b7"):
                cand_out, cand_off = _sim_grouped_reduce(rows, offsets, mode=bug)
                max_diff = max(abs(a - b) for a, b in zip(cand_out, ref_out))
                cons_err = verify_bucket_conservation(cand_off, counts, total_rows=total_rows)
                rejected = (max_diff > 1e-2) or (cons_err is not None)
                self.assertTrue(
                    rejected,
                    f"bug {bug} escaped on seed {seed} (max_diff={max_diff}, cons_err={cons_err})",
                )
                self.assertGreater(max_diff, 1e-2, f"bug {bug} output did not diverge on corner layout seed {seed}")

    def test_uses_nondeterministic_atomics(self):
        self.assertTrue(uses_nondeterministic_atomics("tl.atomic_add(ptr, val)"))
        self.assertTrue(uses_nondeterministic_atomics("atomicAdd(&out[i], v);"))
        self.assertFalse(uses_nondeterministic_atomics("# tl.atomic_add(ptr, val)\nx = y // 2\n"))
        self.assertFalse(uses_nondeterministic_atomics("// atomicAdd(&out[i], v);\nint x = 1;\n"))

    def test_tensorlean_runtime_helpers_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        # 1. Double-run determinism
        a = torch.randn(16, 16, dtype=torch.bfloat16)
        b = a.clone()
        self.assertIsNone(check_double_run_determinism([a], [b], allow_atomic_tol=False))
        b[0, 0] = (b[0, 0].float() + 0.01).to(torch.bfloat16)
        self.assertIsNotNone(check_double_run_determinism([a], [b], allow_atomic_tol=False))
        self.assertIsNone(check_double_run_determinism([a], [b], allow_atomic_tol=True, atol=0.05, rtol=0.0))

        # 2. High-logit override patterns
        q = torch.randn(2, 4, 8, dtype=torch.bfloat16)
        hl_a = build_high_logit_override({"q_nope": q, "sm_scale": 0.125})
        self.assertIn("sm_scale", hl_a)
        self.assertGreater(abs(hl_a["sm_scale"]), 1.0)
        hl_c = build_high_logit_override({"gating_output": torch.randn(4, 16, dtype=torch.float32)})
        self.assertIn("gating_output", hl_c)
        self.assertIsNone(build_high_logit_override({"x": torch.randn(4, 16), "weight": torch.randn(16)}))

        # 3. Masked -inf leading tile override
        ni = build_masked_neginf_override({"gating_output": torch.randn(4, 16, dtype=torch.float32)})
        self.assertTrue(torch.isneginf(ni["gating_output"][0, :8]).all().item())
        self.assertTrue(torch.isfinite(ni["gating_output"][0, 8:]).all().item())

        # 4. Strided, non-16B-aligned NaN-canary view
        ov, canaries = build_strided_view_override({"x": q})
        self.assertIn("x", ov)
        self.assertFalse(ov["x"].is_contiguous())
        self.assertNotEqual(ov["x"].data_ptr() % 16, 0)
        self.assertTrue(torch.equal(ov["x"], q))
        self.assertIsNone(verify_strided_canaries(canaries))
        # Simulate OOB write into row padding canary
        canaries[0][4][0, -1] = 0.0
        self.assertIsNotNone(verify_strided_canaries(canaries))

        # 5. Output canary guard zones
        out_v, rec = alloc_canary_tensor((8, 8), torch.float32, device="cpu", pad_elems=16)
        out_v.zero_()
        self.assertIsNone(verify_canary_tensor(rec))
        rec[0][0] = 1.0
        self.assertIsNotNone(verify_canary_tensor(rec))

    def test_harness_and_adversarial_python_syntax_valid(self):
        here = os.path.dirname(os.path.abspath(__file__))
        targets = [os.path.join(here, "fi_harness.py"), os.path.join(here, "eval_rules.py")]
        adv_dir = os.path.join(here, "adversarial")
        for fn in sorted(os.listdir(adv_dir)):
            if fn.endswith(".py"):
                targets.append(os.path.join(adv_dir, fn))
        for path in targets:
            py_compile.compile(path, doraise=True)


if __name__ == "__main__":
    unittest.main()
