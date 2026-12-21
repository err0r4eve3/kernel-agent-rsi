"""Tests for AST preflight, ledger linting, and closed-index dedup."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kernel_agent_rsi.ledger import COLUMNS, ClosedIndex, lint_ledger
from kernel_agent_rsi.preflight import PreflightPolicy, inspect_source


class TestPreflightAndLedger(unittest.TestCase):
    def test_preflight_catches_violations_without_executing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            bad.write_text(
                "raise RuntimeError('must not execute')\n"
                "import re\n"
                "class Helper: pass\n"
                "def f(x):\n"
                "    d = torch.device('cuda')\n"
                "    return T.call_extern('foo', x._secret, TL_DEVICE_COMPILE_FLAGS)\n",
                encoding="utf-8",
            )
            policy = PreflightPolicy(forbid_classes=True, banned_substrings=("TL_DEVICE_COMPILE_FLAGS",))
            issues = inspect_source(bad, policy)
            rules = {i.rule for i in issues}
            self.assertIn("banned_import", rules)
            self.assertIn("forbid_class", rules)
            self.assertIn("banned_dotted_attr", rules)
            self.assertIn("banned_call", rules)
            self.assertIn("private_attr", rules)
            self.assertIn("banned_substring", rules)

    def test_preflight_clean_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.py"
            good.write_text("import math\ndef add(a, b):\n    return a + b + math.sqrt(4.0)\n", encoding="utf-8")
            self.assertEqual(inspect_source(good, PreflightPolicy()), [])

    def test_ledger_lint_and_closed_index(self):
        header = "\t".join(COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "EXPERIMENTS.tsv"
            ledger.write_text(
                "\n".join([
                    header,
                    "E001\t2026-12-01\tbase\tc6\tload-width\tvec4 K load\tchanged load\tPASS\t-4%\tGAIN\tgood",
                    "E002\t2026-12-02\tE001\tc6\tload-width\tvec8 K load\tchanged load\tPASS\t+2%\tREGRESSION\tregressed",
                ]) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(lint_ledger(ledger)["passed"])
            idx = ClosedIndex.from_tsv(ledger)
            self.assertEqual(len(idx.search(cases=[6], closed_only=True)), 1)
            matrix = idx.family_matrix([6, 12])
            self.assertEqual(matrix["load-width"][6], (1, 2))
            self.assertEqual(matrix["load-width"][12], (0, 0))

            # Shifted column into decision (>40 chars) must fail lint.
            bad_ledger = Path(tmp) / "BAD.tsv"
            long_prose = "X" * 55
            bad_ledger.write_text(
                "\n".join([
                    header,
                    f"E001\t2026-12-01\tbase\tc6\tload-width\thyp\tchg\tPASS\t-1%\t{long_prose}\tnote",
                ]) + "\n",
                encoding="utf-8",
            )
            res = lint_ledger(bad_ledger)
            self.assertFalse(res["passed"])
            self.assertTrue(any("decision" in msg for msg in res["issues"]))


if __name__ == "__main__":
    unittest.main()
