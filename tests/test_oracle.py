"""Tests for mutation-hardened correctness oracle, holdout reservation, and byte floor."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.sparse_attention_demo.sparse_attn import (
    make_inputs,
    make_list_ops,
    max_abs_error,
    mutant_ignore_k,
    mutant_ignore_q,
    mutant_mean_v,
    reference_attention,
    v_negation_probe,
)
from kernel_agent_rsi.oracle import (
    byte_floor_check,
    exercise_same_address,
    reserve_holdout,
    run_mutant_audit,
    validate_holdout_plan,
)


class TestOracle(unittest.TestCase):
    def test_holdout_reserve_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand.py"
            cfg = Path(tmp) / "cfg.py"
            cand.write_text("x = 1\n", encoding="utf-8")
            cfg.write_text("y = 2\n", encoding="utf-8")
            plan = reserve_holdout(cand, cfg, [1, 2, 6], [10, 20], n_holdout=2)
            self.assertEqual(len(plan["holdout_seeds"]), 2)
            self.assertFalse(set(plan["development_seeds"]) & set(plan["holdout_seeds"]))

            bad_overlap = dict(plan, holdout_seeds=[10, 99])
            with self.assertRaises(ValueError):
                validate_holdout_plan(bad_overlap)

            bad_sha = dict(plan, candidate_sha256="not-a-sha")
            with self.assertRaises(ValueError):
                validate_holdout_plan(bad_sha)

    def test_scale_0125_trap_and_scale_10_detection(self):
        ops = make_list_ops(atol=1e-2, rtol=1e-2)
        low = make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=0.125, seed=11)
        ref_low = reference_attention(low)
        for mutant in (mutant_ignore_q, mutant_ignore_k, mutant_mean_v):
            err = max_abs_error(mutant([ops["clone"](x) for x in low]), ref_low)
            self.assertLessEqual(err, 1e-2)

        high_fixtures = [
            make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=1.0, seed=101),
            make_inputs(num_tokens=8, dim=8, num_blocks=4, input_scale=1.0, seed=202),
        ]
        audit = run_mutant_audit(
            reference_attention,
            high_fixtures,
            ops,
            mutants={
                "ignore_q": mutant_ignore_q,
                "ignore_k": mutant_ignore_k,
                "mean_v": mutant_mean_v,
            },
            algebraic_probe=v_negation_probe,
        )
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["killed"], audit["total"])
        self.assertEqual(audit["total"], 7)  # 4 built-in + 3 domain mutants

    def test_same_address_poison_and_v_negation(self):
        ops = make_list_ops(atol=1e-2, rtol=1e-2)
        fixtures = [
            make_inputs(num_tokens=4, dim=4, num_blocks=2, input_scale=1.0, seed=7),
            make_inputs(num_tokens=4, dim=4, num_blocks=2, input_scale=1.0, seed=8),
        ]
        def noop_kernel(args):
            return args[4]

        checks = exercise_same_address(noop_kernel, reference_attention, fixtures, ops, algebraic_probe=v_negation_probe)
        self.assertTrue(all(not c["passed"] for c in checks))

    def test_byte_floor_check(self):
        suspicious = byte_floor_check(
            measured_us=1.8,
            required_bytes=4 * 1024 * 1024,
            copy_bandwidth_gbps=1000.0,
            launch_floor_us=2.0,
        )
        self.assertTrue(suspicious["suspicious"])
        self.assertEqual(suspicious["status"], "SUSPICIOUS_TOO_FAST")

        ok = byte_floor_check(
            measured_us=7.0,
            required_bytes=4 * 1024 * 1024,
            copy_bandwidth_gbps=1000.0,
            launch_floor_us=2.0,
        )
        self.assertFalse(ok["suspicious"])
        self.assertEqual(ok["status"], "OK")

    def test_mutant_audit_requires_two_fixtures_or_probe(self):
        ops = make_list_ops(atol=1e-2, rtol=1e-2)
        one_fixture = [make_inputs(num_tokens=4, dim=4, num_blocks=2, input_scale=1.0, seed=1)]
        with self.assertRaises(ValueError):
            run_mutant_audit(reference_attention, one_fixture, ops)


if __name__ == "__main__":
    unittest.main()
