"""Tests for scripts/leak_check.py (selftest + full repository scan)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "leak_check.py"


class TestLeakCheck(unittest.TestCase):
    def test_selftest_catches_planted_leaks(self):
        proc = subprocess.run([sys.executable, str(SCRIPT), "--selftest"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("SELFTEST PASSED", proc.stdout)

    def test_repo_has_zero_leaks(self):
        proc = subprocess.run([sys.executable, str(SCRIPT), str(REPO_ROOT)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("LEAK CHECK CLEAN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
