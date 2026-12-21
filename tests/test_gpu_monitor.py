"""Tests for pluggable GPU utilization monitors and environment validation."""
from __future__ import annotations

import unittest

from kernel_agent_rsi.gpu_monitor import (
    MockMonitor,
    MxSmiMonitor,
    NvidiaSmiMonitor,
    RocmSmiMonitor,
    make_environment_protocol,
    record_environment_reading,
    validate_environment_protocol,
)


class TestGpuMonitor(unittest.TestCase):
    def test_parsers(self):
        self.assertEqual(NvidiaSmiMonitor.parse_output("0\n"), 0)
        self.assertEqual(NvidiaSmiMonitor.parse_output("  42 \n"), 42)
        self.assertEqual(RocmSmiMonitor.parse_output("GPU[0] : GPU use (%): 13\n"), 13)
        self.assertEqual(MxSmiMonitor.parse_output("  GPU : 0%\n"), 0)
        self.assertEqual(MxSmiMonitor.parse_output("  GPU : 88 %\n"), 88)
        self.assertEqual(MxSmiMonitor.parse_output("  GPU : 0%\n  GPU : 73%\n", device_index=1), 73)

        with self.assertRaises(RuntimeError):
            NvidiaSmiMonitor.parse_output("0\n10\n")
        with self.assertRaises(RuntimeError):
            MxSmiMonitor.parse_output("unexpected format")

    def test_environment_protocol_validation(self):
        proto = make_environment_protocol("mock")
        mon = MockMonitor([0, 0])
        record_environment_reading(proto, mon, "before_percent")
        record_environment_reading(proto, mon, "after_percent")
        ok, reason = validate_environment_protocol(proto)
        self.assertTrue(ok)
        self.assertEqual(reason, "")

        busy = make_environment_protocol("mock")
        busy_mon = MockMonitor([0, 15])
        record_environment_reading(busy, busy_mon, "before_percent")
        record_environment_reading(busy, busy_mon, "after_percent")
        ok, reason = validate_environment_protocol(busy)
        self.assertFalse(ok)
        self.assertIn("external physical GPU activity", reason)

        err = make_environment_protocol("mock")
        err_mon = MockMonitor([RuntimeError("smi missing"), 0])
        record_environment_reading(err, err_mon, "before_percent")
        record_environment_reading(err, err_mon, "after_percent")
        ok, reason = validate_environment_protocol(err)
        self.assertFalse(ok)
        self.assertIn("monitor error", reason)


if __name__ == "__main__":
    unittest.main()
