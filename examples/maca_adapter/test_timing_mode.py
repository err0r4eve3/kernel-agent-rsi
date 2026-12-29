#!/usr/bin/env python3
"""warm timing must never ask the host benchmark to flush, on the single and the multi path."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import c600_polymorphic_bridge as poly
import c600_prefill_dense_adapter as dense
import c600_prefill_moe_adapter as moe

# Writes a perf report for whatever cases it is asked for and records the flush request.
HOST = """import json, os, sys
with open(os.environ["HOST_LOG"], "w") as f:
    json.dump({k: os.environ.get(k) for k in ("KARSI_FLUSH_BYTES", "KARSI_TIMING_MODE", "KARSI_PRELOAD_MS", "KARSI_CLEAN_L2_FLUSH")}, f)
args = sys.argv[1:]
out = args[args.index("--output") + 1]
flag = "--cases" if "--cases" in args else "--batches"
names = []
for a in args[args.index(flag) + 1:]:
    if a.startswith("--"):
        break
    names.append(a)
lies = os.environ.get("HOST_FLUSHES") == "1"
call = {"kernels": [{"duration_us": 5.0}], "wall_us": 7.5}
if lies:
    call["pre_call_flushed"] = True
if flag == "--cases":
    doc = {"rows": [{"case": n, "kernel_sum": {"soft_fp8": {"calls": [call] * 3}}} for n in names]}
else:
    row = {"samples_us": [5.0] * 3, "wall_us": 7.5}
    if lies:
        row["pre_call_flushes"] = 3
    doc = {"cases": {n: row for n in names}}
with open(out, "w") as f:
    json.dump(doc, f)
"""


class TimingModeTest(unittest.TestCase):
    def bench(self, module, action, mode, host_flushes=False):
        cid = next(iter(module._CASE_BY_ID))
        with tempfile.TemporaryDirectory() as td:
            host = os.path.join(td, "host.py")
            with open(host, "w") as f:
                f.write(HOST)
            log = os.path.join(td, "log.json")
            cmd = f"{sys.executable} {host}"
            env = {"C600_BENCH_CMD": cmd, "C600_MOE_BENCH_CMD": cmd, "HOST_LOG": log,
                   "KARSI_FLUSH_BYTES": "999", "HOST_FLUSHES": "1" if host_flushes else "0"}
            argv = [action, "--artifact", os.path.join(td, "a.so"), "--samples", "3", "--flush-bytes", "4096",
                    "--case" if action == "bench-single" else "--cases", str(cid), "--timing-mode", mode]
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = module.main(argv)
            with open(log) as f:
                return rc, json.load(f), out.getvalue()

    def test_flush_request_follows_timing_mode(self):
        for module in (dense, moe):
            for action in ("bench-single", "bench-multi"):
                for mode, want in (("warm", "0"), ("cold", "4096")):
                    with self.subTest(module=module.__name__, action=action, mode=mode):
                        rc, seen, out = self.bench(module, action, mode)
                        self.assertEqual(rc, 0)
                        self.assertEqual(seen, {
                            "KARSI_FLUSH_BYTES": want,
                            "KARSI_TIMING_MODE": mode,
                            "KARSI_PRELOAD_MS": "200",
                            "KARSI_CLEAN_L2_FLUSH": "1",
                        })
                        parsed = json.loads(out)
                        entry = next(iter(parsed["cases"].values())) if "cases" in parsed else parsed
                        self.assertEqual(entry["wall_us"], 7.5)

    def test_warm_rejects_a_host_that_flushed_anyway(self):
        for module in (dense, moe):
            with self.subTest(module=module.__name__):
                rc, _, out = self.bench(module, "bench-multi", "warm", host_flushes=True)
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")

    def test_polymorphic_bridge_reports_no_flush_when_warm(self):
        for mode, want in (("warm", 0), ("cold", 4096)):
            with self.subTest(mode=mode):
                args = poly.parse_args(["bench-multi", "--manifest", "m", "--samples", "1", "--flush-bytes", "4096", "--timing-mode", mode])
                out = io.StringIO()
                with mock.patch.object(poly, "load_cases", return_value=[{"id": 1}]), mock.patch.object(
                    poly, "_resolve_candidate", return_value=(lambda: None)
                ), contextlib.redirect_stdout(out):
                    self.assertEqual(poly.cmd_bench_multi({"mode": "x"}, args), 0)
                self.assertEqual(json.loads(out.getvalue())["cases"]["1"]["flush_bytes"], want)

    def test_polymorphic_bridge_gpu_clean_flush_preload_and_wall_timing(self):
        for mode, want_flushes in (("cold", 3), ("warm", 0)):
            with self.subTest(mode=mode):
                fake_torch = mock.MagicMock()
                fake_torch.cuda.is_available.return_value = True
                ev = mock.MagicMock()
                ev.elapsed_time.return_value = 0.025  # 25 us
                fake_torch.cuda.Event.return_value = ev
                args = poly.parse_args(["bench-multi", "--manifest", "m", "--samples", "3", "--flush-bytes", "4096", "--timing-mode", mode])
                out = io.StringIO()
                with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                        mock.patch.object(poly, "preload_gpu_steady") as preload_mock, \
                        mock.patch.object(poly, "load_cases", return_value=[{"id": 1, "label": "c1"}]), \
                        mock.patch.object(poly, "_resolve_candidate", return_value=(lambda: None)), \
                        contextlib.redirect_stdout(out):
                    self.assertEqual(poly.cmd_bench_multi({"mode": "python_dir"}, args), 0)
                row = json.loads(out.getvalue())["cases"]["1"]
                self.assertEqual(preload_mock.call_count, 1)
                self.assertEqual(row["pre_call_flushes"], want_flushes)
                self.assertAlmostEqual(row["gpu_event_us"], 25.0, places=2)
                self.assertIn("wall_us", row)
                if mode == "warm":
                    self.assertEqual(fake_torch.sum.call_count, 0)
                    self.assertEqual(fake_torch.cuda._sleep.call_count, 3)
                else:
                    self.assertGreaterEqual(fake_torch.sum.call_count, 3)

    def test_maca_op_probes_header_f32_to_f16_exponent_carry_and_nan_poison(self):
        import shutil
        import subprocess

        cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        self.assertIsNotNone(cxx, "host C++ compiler required to verify karsi_maca_op_probes.cuh")
        hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes", "karsi_maca_op_probes.cuh")
        prog = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include "karsi_maca_op_probes.cuh"
int main() {
    // 0.99975586f (0x3F7FF000, exp=14, mant=0x7FF000) rounds mantissa 0x3FF -> 0x400,
    // which MUST carry into exponent 15 -> 0x3C00 (1.0 in FP16), NOT 0x3800|0x400 = 0x3C00/0x3BFF corruption!
    // And 1.9995117f (0x3FFFF000, exp=15 (0x3C00), mant=0x7FF000 -> rounded_mant=0x400):
    // buggy '|' computes (15 << 10) | 0x400 = 0x3C00 (1.0, off by 1.0!), whereas '+' computes 0x4000 (2.0)!
    float near_two = std::ldexp(2.0f - std::ldexp(1.0f, -11), 0); // 1.99951171875f -> rounds to 2.0f (0x4000)
    assert(karsi_f32_to_f16_rn(near_two) == 0x4000u);
    assert(karsi_f32_to_f16_rn(-near_two) == 0xC000u);
    assert(karsi_f32_to_f16_rn(0.99975586f) == 0x3C00u);
    uint16_t holes[4] = {0, 0, 0, 0};
    karsi_poison_f16_nan_holes(holes, 4);
    for (int i = 0; i < 4; ++i) assert((holes[i] & 0x7C00u) == 0x7C00u && (holes[i] & 0x03FFu) != 0u);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "check_probes.cpp")
            exe = os.path.join(td, "check_probes")
            with open(src, "w", encoding="utf-8") as f:
                f.write(prog)
            subprocess.run([cxx, "-std=c++17", "-Werror", "-I", os.path.dirname(hdr), src, "-o", exe], check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
