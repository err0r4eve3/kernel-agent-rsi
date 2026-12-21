"""Unit and CLI tests for kernel_agent_rsi.pruning and kernel_agent_rsi.routing."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kernel_agent_rsi.pruning import (
    BettingEProcessMonitor,
    CandidateStep,
    ConformalRiskCalibrator,
    EliteArchiveContext,
    ShapeEarlyStopper,
    calibrate_shape_stopper,
)
from kernel_agent_rsi.routing import fit_router


class TestEliteArchiveContext(unittest.TestCase):
    def test_isolation_hysteresis_and_capacity(self):
        ctx = EliteArchiveContext(capacity=2, baseline_speedup=1.0, min_rel_gain=0.05)
        self.assertFalse(ctx.observe(CandidateStep(0, "pruned", "h0", False, True, True, 3.0)))
        self.assertFalse(ctx.observe(CandidateStep(1, "compile_err", "h1", True, False, False, 3.0)))
        self.assertFalse(ctx.observe(CandidateStep(2, "wrong", "h2", True, True, False, 3.0)))
        self.assertFalse(ctx.observe(CandidateStep(3, "tiny", "h3", True, True, True, 1.04)))
        self.assertTrue(ctx.observe(CandidateStep(4, "good1", "h4", True, True, True, 1.20)))
        self.assertTrue(ctx.observe(CandidateStep(5, "good2", "h5", True, True, True, 1.50)))
        # Below worst elite (1.20) * 1.05 = 1.26 -> rejected
        self.assertFalse(ctx.observe(CandidateStep(6, "mid", "h6", True, True, True, 1.25)))
        self.assertTrue(ctx.observe(CandidateStep(7, "great", "h7", True, True, True, 1.80)))

        self.assertEqual([e.code for e in ctx.elites()], ["great", "good2"])
        self.assertAlmostEqual(ctx.best_speedup(), 1.80)
        rendered = ctx.render_prompt_context()
        self.assertIn("great", rendered)
        self.assertNotIn("pruned", rendered)
        self.assertNotIn("wrong", rendered)
        self.assertNotIn("compile_err", rendered)


class TestConformalRiskCalibrator(unittest.TestCase):
    def test_cold_start_floor_and_roundtrip(self):
        cal = ConformalRiskCalibrator(n_grid=5, alpha=0.10, m0=9, audit_prob=0.10, use_mix=True, seed=123)
        self.assertEqual(cal.min_samples_for_alpha(), 9)
        self.assertTrue(cal.should_measure_full())

        for _ in range(8):
            st = cal.update([0.0, 0.0, 0.0, 0.0, 0.2])
            self.assertEqual(st.k, 0)
        st9 = cal.update([0.0, 0.0, 0.0, 0.0, 0.2])
        self.assertEqual(st9.k, 3)
        self.assertGreaterEqual(st9.mix_prob, 0.0)
        self.assertLess(st9.mix_prob, 1.0)
        self.assertIn(cal.sample_threshold_index(), (3, 4))

        restored = ConformalRiskCalibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
        self.assertEqual(restored.n_cal, cal.n_cal)
        self.assertEqual(restored.current_k, cal.current_k)
        self.assertAlmostEqual(restored.mix_prob, cal.mix_prob)

    def test_monotone_envelope_and_validation(self):
        cal = ConformalRiskCalibrator(n_grid=4, alpha=0.20, m0=5, use_mix=False)
        with self.assertRaises(ValueError):
            cal.update([0.1, 0.1, 0.2, 0.3])  # index 0 must be 0.0
        with self.assertRaises(ValueError):
            cal.update([0.0, 0.1, 1.5, 0.2])  # out of [0, 1]
        for _ in range(5):
            # Non-monotone raw loss [0.0, 0.5, 0.0, 0.0] -> envelope [0.0, 0.5, 0.5, 0.5]
            cal.update([0.0, 0.5, 0.0, 0.0])
        self.assertEqual(cal.current_k, 0)

    def test_include_false_skips_update(self):
        cal = ConformalRiskCalibrator(n_grid=3, alpha=0.10, m0=2)
        st = cal.update([0.0, 0.0, 0.0], include=False)
        self.assertEqual(st.n_cal, 0)


class TestBettingEProcessMonitor(unittest.TestCase):
    def test_alarm_cert_and_roundtrip(self):
        safe = BettingEProcessMonitor(alpha=0.10, delta=0.05)
        for _ in range(80):
            st_safe = safe.update(0.01)
        self.assertFalse(st_safe.alarmed)
        self.assertTrue(st_safe.certified)

        drift = BettingEProcessMonitor(alpha=0.10, delta=0.05)
        for _ in range(25):
            st_drift = drift.update(0.40)
        self.assertTrue(st_drift.alarmed)

        restored = BettingEProcessMonitor.from_dict(json.loads(json.dumps(drift.to_dict())))
        self.assertEqual(restored.state().n, drift.state().n)
        self.assertEqual(restored.state().alarmed, drift.state().alarmed)


class TestShapeEarlyStopper(unittest.TestCase):
    def test_t_and_bayes_rules_and_guard(self):
        stopper_t = ShapeEarlyStopper(lambda_=0.0, k_min=3, delta=0.05, rule="t", incumbent_mean=0.2)
        self.assertFalse(stopper_t.update(-0.2, 0.2))
        self.assertFalse(stopper_t.update(-0.2, 0.2))
        self.assertTrue(stopper_t.update(-0.2, 0.2))

        # Guard vetoes stopping if candidate's own running mean beats incumbent_mean.
        guarded = ShapeEarlyStopper(lambda_=0.0, k_min=3, delta=0.05, rule="t", incumbent_mean=0.1)
        self.assertFalse(guarded.update(0.2, 0.5))
        self.assertFalse(guarded.update(0.2, 0.5))
        self.assertFalse(guarded.update(0.2, 0.5))

        stopper_b = ShapeEarlyStopper(lambda_=0.10, k_min=3, delta=0.05, rule="bayes")
        self.assertFalse(stopper_b.update(-0.4, 0.2))
        self.assertFalse(stopper_b.update(-0.4, 0.2))
        self.assertTrue(stopper_b.update(-0.4, 0.2))

    def test_calibrate_shape_stopper(self):
        curves = {
            -1.0: [0.0] * 12,
            0.0: [0.0] * 12,
            1.0: [0.5] * 12,
        }
        self.assertEqual(calibrate_shape_stopper(curves, alpha=0.10), 0.0)
        # Tuple input and impossible alpha -> None (disabled)
        self.assertIsNone(calibrate_shape_stopper(([-1.0, 0.0], [[0.5, 0.5]] * 5), alpha=0.10))
        with self.assertRaises(ValueError):
            calibrate_shape_stopper({0.0: [float("nan")]}, alpha=0.10)


class TestShapeRouter(unittest.TestCase):
    def test_all_strategies_and_fallback(self):
        features = [(64.0, 64.0), (128.0, 64.0), (256.0, 64.0), (512.0, 64.0), (1024.0, 64.0), (2048.0, 64.0)]

        def measure(point_idx: int, cand_idx: int) -> float:
            seq = features[point_idx][0]
            if cand_idx == 0:
                return 8.0 + 0.005 * seq
            if cand_idx == 1:
                return 2.0 + 0.025 * seq
            return 12.0 + 0.001 * seq

        for strat in ("interpolate", "pair", "full", "project", "midpoint"):
            router = fit_router(features, candidates=3, measure=measure, budget=11, fallback=0, strategy=strat)
            self.assertLessEqual(len(router.probes), 11)
            # Out of domain returns fallback unless extrapolate=True.
            self.assertEqual(router.select((16.0, 64.0)), 0)
            table = router.compile_table(features)
            self.assertEqual(len(table), len(features))
            self.assertIn(router.select((2048.0, 64.0)), (0, 1, 2))


class TestPruningCLI(unittest.TestCase):
    def test_cli_calibrate_and_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            crc_file = Path(tmp) / "crc.json"
            crc_file.write_text(json.dumps([[0.0, 0.0, 0.0, 0.3]] * 10), encoding="utf-8")
            p1 = subprocess.run(
                [sys.executable, "-m", "kernel_agent_rsi.cli", "calibrate-crc", str(crc_file), "--alpha", "0.10"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            out1 = json.loads(p1.stdout)
            self.assertEqual(out1["n_cal"], 10)
            self.assertEqual(out1["k"], 2)

            mon_file = Path(tmp) / "mon.json"
            mon_file.write_text(json.dumps([0.45] * 25), encoding="utf-8")
            p2 = subprocess.run(
                [sys.executable, "-m", "kernel_agent_rsi.cli", "monitor-loss", str(mon_file), "--alpha", "0.10"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p2.returncode, 2, p2.stderr)
            out2 = json.loads(p2.stdout)
            self.assertTrue(out2["alarmed"])


if __name__ == "__main__":
    unittest.main()
