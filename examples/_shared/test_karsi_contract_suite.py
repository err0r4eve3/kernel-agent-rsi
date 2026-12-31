#!/usr/bin/env python3
"""Tests of the probe suite that every shipped operator contract holds. A fake torch stands in for the GPU."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import karsi_contract_suite as suite  # noqa: E402


class FakeTensor:
    def __init__(self, value: int, size: int):
        self.value, self.size = value, size

    def numel(self) -> int:
        return self.size


def fake_torch(works) -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None)

    def zeros(*_args, **_kwargs):
        if not works():
            raise RuntimeError("device lost")
        return types.SimpleNamespace(__add__=None)

    torch.zeros = zeros
    return torch


CASES = [
    {"name": "large", "args": (FakeTensor(3, 900),)},
    {"name": "small", "args": (FakeTensor(1, 10),)},
    {"name": "middle", "args": (FakeTensor(2, 200),)},
]


class ContractSuiteTest(unittest.TestCase):
    def run_suite(self, candidate: str, works=lambda: True, check_static=lambda _src: []):
        """Returns the exit code, the status lines and the failure lines. The control adds one."""
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, body in {"control": "def run(x):\n    return x.value + 1\n", "candidate": candidate}.items():
                paths[name] = os.path.join(tmp, name + ".py")
                with open(paths[name], "w", encoding="utf-8") as fh:
                    fh.write(body)
            argv = ["probe", "--control", paths["control"], "--candidate", paths["candidate"], "--case", "micro_suite"]
            out, err = io.StringIO(), io.StringIO()
            differs = lambda ref, got: None if ref == got else f"out[0] {got} != {ref}"
            with mock.patch.dict(sys.modules, {"torch": fake_torch(works)}), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(suite, "_karsi_difference", differs), \
                    mock.patch.object(suite, "_karsi_device_works", works), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    self.assertRaises(SystemExit) as stop:
                suite._karsi_main(lambda _device: list(CASES), check_static, "flashinfer_run", "P1", "P6")
            return stop.exception.code, out.getvalue().split("\n")[:-1], err.getvalue().split("\n")[:-1]

    def test_every_probe_runs_and_the_smallest_comes_first(self):
        code, status, failures = self.run_suite("def run(x):\n    return x.value + (1 if x.value == 2 else 0)\n")
        self.assertEqual(code, 1)
        self.assertEqual(status, ["run small", "failed small", "run middle", "ok middle", "run large", "failed large"])
        self.assertEqual(failures, ["small: out[0] 1 != 2", "large: out[0] 3 != 4"])

    def test_a_correct_kernel_passes(self):
        code, status, failures = self.run_suite("def run(x):\n    return 1 + x.value\n")
        self.assertEqual((code, len(status), failures), (0, 6, []))

    def test_the_reason_of_a_compiler_error_comes_first(self):
        code, _, failures = self.run_suite(
            "def run(x):\n    raise ValueError('at 3:9:\\n    o = tl.dot(q, h)\\n        ^\\nq is not defined')\n")
        self.assertEqual(code, 1)
        self.assertEqual(failures[0], "small: candidate raised ValueError: q is not defined | at 3:9:")

    def test_a_candidate_cannot_choose_the_exit_code(self):
        for want, body in ((70, "import sys\nsys.exit(77)\n"), (1, "def run(x):\n    raise SystemExit(77)\n")):
            code, _, failures = self.run_suite(body)
            self.assertEqual(code, want, body)
            self.assertIn("SystemExit", failures[0])

    def test_a_kernel_that_triton_refuses_is_not_a_wrong_result(self):
        # A module of the package "triton" raises, as the compiler and the launcher do.
        triton = "import types\nt = types.ModuleType('triton.runtime.jit')\nexec('def launch(o): raise KeyError(o)', t.__dict__)\n"
        refused = "candidate did not build: KeyError: 'maxnreg'"
        for name, body, want in (
            ("every probe", "def run(x):\n    t.launch('maxnreg')\n", 70),
            ("one probe", "def run(x):\n    return t.launch('maxnreg') if x.value == 1 else x.value + 1\n", 1),
            ("one probe, and the others are wrong", "def run(x):\n    return t.launch('maxnreg') if x.value == 1 else 0\n", 1),
        ):
            code, _, failures = self.run_suite(triton + body)
            self.assertEqual((code, failures[0]), (want, "small: " + refused), name)
        driver = triton.replace("KeyError(o)", 'RuntimeError("Triton Error [HIP]: Code: 1, Messsage: " + o)')
        code, _, failures = self.run_suite(driver + "def run(x):\n    t.launch('invalid argument')\n")
        self.assertEqual(code, 1, "the driver launches only what was built")
        self.assertTrue(failures[0].startswith("small: candidate raised RuntimeError: Triton Error [HIP]"), failures[0])
        code, _, failures = self.run_suite(triton + "def run(x):\n    t.launch('fault')\n", works=lambda: False)
        self.assertEqual((code, len(failures)), (1, 1), "a kernel that breaks the device has run")

    def test_probes_after_a_lost_device_do_not_run(self):
        code, status, failures = self.run_suite("def run(x):\n    raise RuntimeError('fault')\n", works=lambda: False)
        self.assertEqual((code, status, len(failures)), (1, ["run small", "failed small"], 1))

    def test_a_static_problem_stops_before_the_device(self):
        code, status, failures = self.run_suite("", check_static=lambda _src: ["P1: no entry"])
        self.assertEqual((code, status, failures), (1, [], ["P1: no entry"]))


if __name__ == "__main__":
    unittest.main()
