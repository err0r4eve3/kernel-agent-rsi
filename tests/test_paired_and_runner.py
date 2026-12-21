"""End-to-end tests for process-isolated paired benchmarking, resumable runner, and freeze."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from kernel_agent_rsi.ledger import freeze_delivery
from kernel_agent_rsi.paired import balanced_order, run_paired_benchmark
from kernel_agent_rsi.runner import (
    EXIT_DEADLINE,
    collect_attempt,
    follow_attempt,
    prepare_attempt,
    start_attempt,
    status_attempt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPairedAndRunner(unittest.TestCase):
    def test_balanced_order(self):
        self.assertEqual(balanced_order(2), [0, 1, 1, 0])
        self.assertEqual(balanced_order(4), [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertEqual(balanced_order(4).count(0), balanced_order(4).count(1))
        with self.assertRaises(ValueError):
            balanced_order(1)

    def test_isolated_paired_benchmark_gain(self):
        adapter = REPO_ROOT / "examples" / "sparse_attention_demo" / "synthetic_adapter.py"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ctrl = base / "ctrl.json"
            cand = base / "cand.json"
            ctrl.write_text(json.dumps({"latency_us": 50.0, "jitter_pct": 0.2, "correct": True}), encoding="utf-8")
            cand.write_text(json.dumps({"latency_us": 45.0, "jitter_pct": 0.2, "correct": True}), encoding="utf-8")

            res = run_paired_benchmark(
                adapter_path=adapter,
                control_path=ctrl,
                candidate_path=cand,
                cases=[6],
                output_dir=base / "out",
                procs=4,
                samples=5,
                timing_mode="cold",
                monitor_name="noop",
                flush_bytes=1024,
            )
            self.assertEqual(res["verdicts"][0]["verdict"], "GAIN")
            self.assertTrue(Path(res["verdict_md"]).is_file())
            self.assertTrue(Path(res["paired_json"]).is_file())

    def test_cold_mode_requires_flush_l2(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            no_flush = base / "no_flush_adapter.py"
            no_flush.write_text(
                "def make_inputs(case, mode='public', seed=1): return {}\n"
                "def check_correct(src, case, inp): return True\n"
                "def time_once_us(src, case, inp): return 10.0\n",
                encoding="utf-8",
            )
            ctrl = base / "ctrl.json"
            ctrl.write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_paired_benchmark(
                    adapter_path=no_flush,
                    control_path=ctrl,
                    candidate_path=ctrl,
                    cases=[1],
                    output_dir=base / "out",
                    procs=2,
                    samples=3,
                    timing_mode="cold",
                )

    def test_runner_lifecycle_and_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = base / "job.py"
            script.write_text(
                "from pathlib import Path\nPath('result.txt').write_text('ok\\n', encoding='utf-8')\n",
                encoding="utf-8",
            )
            attempt = base / "attempt"
            prepare_attempt(
                attempt,
                job_id="unit-job",
                command=[sys.executable, "job.py"],
                files={"job.py": script},
                expected_outputs=["result.txt"],
                transport="local",
            )
            self.assertEqual(status_attempt(attempt)["state"], "PREPARED")
            start_attempt(attempt)
            st = follow_attempt(attempt, timeout_s=10.0)
            self.assertEqual(st["state"], "SUCCEEDED")

            dest = base / "collected"
            summary = collect_attempt(attempt, dest)
            self.assertTrue(summary["verified"])
            self.assertEqual((dest / "result.txt").read_text(encoding="utf-8"), "ok\n")

            freeze_dir = base / "freeze"
            freeze = freeze_delivery(script, [dest / "result.txt"], freeze_dir)
            self.assertTrue((freeze_dir / "FREEZE.json").is_file())
            self.assertTrue((freeze_dir / "SHA256SUMS").is_file())
            self.assertEqual(len(freeze["artifacts"]), 2)

    def test_runner_follow_timeout_returns_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = base / "slow.py"
            script.write_text("import time\ntime.sleep(2.0)\n", encoding="utf-8")
            attempt = base / "slow_attempt"
            prepare_attempt(
                attempt,
                job_id="slow-job",
                command=[sys.executable, "slow.py"],
                files={"slow.py": script},
                transport="local",
            )
            start_attempt(attempt)
            st = follow_attempt(attempt, timeout_s=0.15, poll_interval_s=0.05)
            self.assertEqual(st["state"], "DEADLINE_REACHED")
            self.assertEqual(st["exit_code"], EXIT_DEADLINE)
            # Wait for clean exit so tempdir cleanup does not race.
            final = follow_attempt(attempt, timeout_s=5.0, poll_interval_s=0.05)
            self.assertEqual(final["state"], "SUCCEEDED")


if __name__ == "__main__":
    unittest.main()
