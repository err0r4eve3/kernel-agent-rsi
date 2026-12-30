#!/usr/bin/env python3
"""Unit tests for localized tensor mismatch coordinate, ratio, and slice diagnostics."""

from __future__ import annotations

import glob
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class MismatchDiagTest(unittest.TestCase):
    def test_all_shipped_contracts_include_localized_mismatch_helper(self):
        contracts = sorted(glob.glob(os.path.join(HERE, "..", "*_adapter", "contracts", "*.json")))
        self.assertEqual(len(contracts), 6, contracts)
        for path in contracts:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            body = doc["micro_cases"][0]["script_body"]
            self.assertIn("def _loc_detail(", body, path)
            self.assertIn("worst_at=", body, path)
            self.assertIn("by_dim0=", body, path)
            compile(body, path, "exec")


if __name__ == "__main__":
    unittest.main()
