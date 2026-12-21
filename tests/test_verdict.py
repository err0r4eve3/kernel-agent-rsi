"""Tests for the 7-state paired-difference verdict engine."""
from __future__ import annotations

import unittest

from kernel_agent_rsi.gpu_monitor import ENVIRONMENT_SCHEMA
from kernel_agent_rsi.verdict import (
    COLD_SCHEMA,
    Verdict,
    evaluate_case,
    exit_code_for_verdicts,
    render_verdict_markdown,
)


def _base_row(**overrides):
    row = {
        "case": 6,
        "timing_mode": "cold",
        "control_source_sha256": "a" * 64,
        "candidate_source_sha256": "b" * 64,
        "control_cache_dir": "/tmp/cache-a",
        "candidate_cache_dir": "/tmp/cache-b",
        "control_native_signature": "sig-ctrl",
        "candidate_native_signature": "sig-cand",
        "native_changed_between_preflight_and_timing": False,
        "native_preflight_passed": True,
        "unchanged_control_case": False,
        "correct": True,
        "pairs_us": [[50.0, 46.0], [50.2, 46.1], [49.9, 45.9], [50.1, 46.0]],
        "cold_protocols": {
            "control": [{"schema": COLD_SCHEMA, "flush_bytes": 1024, "samples": 10, "pre_call_flushes": 10, "aggregation": "median"}] * 4,
            "candidate": [{"schema": COLD_SCHEMA, "flush_bytes": 1024, "samples": 10, "pre_call_flushes": 10, "aggregation": "median"}] * 4,
        },
        "environment_protocols": {
            "control": [{"schema": ENVIRONMENT_SCHEMA, "backend": "mock", "before_percent": 0, "after_percent": 0}] * 4,
            "candidate": [{"schema": ENVIRONMENT_SCHEMA, "backend": "mock", "before_percent": 0, "after_percent": 0}] * 4,
        },
    }
    row.update(overrides)
    return row


class TestVerdictEngine(unittest.TestCase):
    def test_gain(self):
        res = evaluate_case(_base_row(), expected_flush_bytes=1024)
        self.assertEqual(res.verdict, Verdict.GAIN)
        self.assertGreater(res.mean_reduction_pct, 7.0)
        self.assertEqual(exit_code_for_verdicts([res]), 0)
        md = render_verdict_markdown([res])
        self.assertIn("`GAIN`", md)

    def test_regression(self):
        res = evaluate_case(_base_row(pairs_us=[[50.0, 54.0], [50.1, 54.2], [49.9, 53.9], [50.0, 54.1]]))
        self.assertEqual(res.verdict, Verdict.REGRESSION)
        self.assertLess(res.mean_reduction_pct, -7.0)
        self.assertEqual(exit_code_for_verdicts([res]), 0)

    def test_inconclusive_small_diff(self):
        res = evaluate_case(_base_row(pairs_us=[[50.0, 49.9], [50.0, 49.95], [50.0, 49.92], [50.0, 49.98]]))
        self.assertEqual(res.verdict, Verdict.INCONCLUSIVE)

    def test_inconclusive_too_few_pairs(self):
        row = _base_row(pairs_us=[[50.0, 45.0], [50.0, 45.0]])
        row["cold_protocols"]["control"] = row["cold_protocols"]["control"][:2]
        row["cold_protocols"]["candidate"] = row["cold_protocols"]["candidate"][:2]
        row["environment_protocols"]["control"] = row["environment_protocols"]["control"][:2]
        row["environment_protocols"]["candidate"] = row["environment_protocols"]["candidate"][:2]
        res = evaluate_case(row, min_pairs=3)
        self.assertEqual(res.verdict, Verdict.INCONCLUSIVE)

    def test_noisy_opposing_halves(self):
        res = evaluate_case(_base_row(pairs_us=[[50.0, 46.0], [50.0, 46.2], [50.0, 54.0], [50.0, 54.1]]))
        self.assertEqual(res.verdict, Verdict.NOISY)

    def test_noisy_opposing_prior_run(self):
        res = evaluate_case(_base_row(prior_run_verdicts=["REGRESSION"]))
        self.assertEqual(res.verdict, Verdict.NOISY)

    def test_control_only_same_source_aa(self):
        row = _base_row(
            candidate_source_sha256="a" * 64,
            candidate_cache_dir="/tmp/cache-a",
            candidate_native_signature="sig-ctrl",
            pairs_us=[[50.0, 50.05], [50.0, 49.95], [50.0, 50.02], [50.0, 49.98]],
        )
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CONTROL_ONLY)

    def test_control_only_aa_drift_triggers_check_measurement(self):
        row = _base_row(
            candidate_source_sha256="a" * 64,
            candidate_cache_dir="/tmp/cache-a",
            candidate_native_signature="sig-ctrl",
            pairs_us=[[50.0, 45.0], [50.0, 45.1], [50.0, 44.9], [50.0, 45.0]],
        )
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)
        self.assertEqual(exit_code_for_verdicts([res]), 2)

    def test_control_only_unchanged_case(self):
        row = _base_row(candidate_native_signature="sig-ctrl", unchanged_control_case=True)
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CONTROL_ONLY)

    def test_incorrect(self):
        res = evaluate_case(_base_row(correct=False))
        self.assertEqual(res.verdict, Verdict.INCORRECT)
        self.assertEqual(exit_code_for_verdicts([res]), 2)

    def test_check_measurement_nonzero_gpu_load(self):
        row = _base_row()
        row["environment_protocols"]["candidate"][0]["after_percent"] = 25
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)
        self.assertEqual(res.n_pairs, 4)  # Raw timing preserved

    def test_check_measurement_cold_flush_mismatch(self):
        row = _base_row()
        row["cold_protocols"]["control"][0]["pre_call_flushes"] = 9
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)

    def test_check_measurement_identical_native_signature(self):
        row = _base_row(candidate_native_signature="sig-ctrl")
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)

    def test_check_measurement_native_drift(self):
        row = _base_row(native_changed_between_preflight_and_timing=True)
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)

    def test_check_measurement_shared_cache_for_distinct_sources(self):
        row = _base_row(candidate_cache_dir="/tmp/cache-a")
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)

    def test_check_measurement_protocol_count_mismatch(self):
        row = _base_row()
        row["environment_protocols"]["candidate"] = row["environment_protocols"]["candidate"][:2]
        res = evaluate_case(row)
        self.assertEqual(res.verdict, Verdict.CHECK_MEASUREMENT)

    def test_check_measurement_empty_pairs_aa_and_unchanged(self):
        aa_empty = _base_row(candidate_source_sha256="a" * 64, candidate_cache_dir="/tmp/cache-a", pairs_us=[])
        self.assertEqual(evaluate_case(aa_empty).verdict, Verdict.CHECK_MEASUREMENT)
        unchanged_empty = _base_row(unchanged_control_case=True, pairs_us=[])
        self.assertEqual(evaluate_case(unchanged_empty).verdict, Verdict.CHECK_MEASUREMENT)


if __name__ == "__main__":
    unittest.main()
