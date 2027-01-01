"""Tests for the three-mode C600 polymorphic bridge and dual-track Wave64 skeletons."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import c600_polymorphic_bridge as bridge  # noqa: E402


def pinned(root: Path, manifest: dict) -> dict:
    """Add the digests of the reference and trace files, as an operator does."""
    cfg = manifest[manifest["mode"]]
    names = [cfg.get("reference_module") or cfg.get("module_path"), cfg.get("trace_path")]
    return {**manifest, "judge_sha256": {n: bridge._sha256_file(root / n) for n in names if n}}


class TestC600PolymorphicBridge(unittest.TestCase):
    def _run_cli(self, *args: str) -> tuple[int, dict]:
        proc = subprocess.run(
            [sys.executable, str(HERE / "c600_polymorphic_bridge.py"), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        data = json.loads(proc.stdout.strip()) if proc.stdout.strip() else {}
        return proc.returncode, data

    def test_python_dir_mode_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kernel.py").write_text(
                "def run(x=1, y=2):\n    return x * 3 + y\n"
                "def reference(x=1, y=2):\n    return x * 3 + y\n",
                encoding="utf-8",
            )
            manifest = root / "benchmark_manifest.json"
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "name": "py_fixture",
                        "mode": "python_dir",
                        "backend": "maca",
                        "arch_target": "xcore1500",
                        "python_dir": {
                            "module_path": "kernel.py",
                            "entry_fn": "run",
                            "reference_fn": "reference",
                            "cases": [{"id": 1, "args": {"x": 2, "y": 5}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
            rc, insp = self._run_cli("inspect", "--manifest", str(manifest), "--cases", "1")
            self.assertEqual(rc, 0)
            self.assertEqual(insp["mode"], "python_dir")
            self.assertIn("--dlink-asm", insp["recommended_flags"])

            art = root / "art.json"
            rc, comp = self._run_cli("compile", "--manifest", str(manifest), "--artifact", str(art))
            self.assertEqual(rc, 0)
            self.assertTrue(art.is_file())
            self.assertEqual(comp["mode"], "python_dir")

            rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--cases", "1")
            self.assertEqual(rc, 0)
            self.assertTrue(chk["passed"])

            rc, bch = self._run_cli("bench-multi", "--manifest", str(manifest), "--cases", "1", "--samples", "3")
            self.assertEqual(rc, 0)
            self.assertEqual(len(bch["cases"]), 1)

    def test_cpp_extension_mode_contract_with_dlink_asm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build").mkdir()
            (root / "ext_wrap.py").write_text(
                "def forward(m=16):\n    return m * 2\n",
                encoding="utf-8",
            )
            (root / "reference.py").write_text("def reference(m=16):\n    return m * 2\n", encoding="utf-8")
            (root / "fake_build.py").write_text(
                "import shutil, sys\n"
                "shutil.copy2('ext_wrap.py', 'build/ext.py')\n"
                "print('maca info : Used 96 MTregisters, 32 STregisters, 16 KiB WSM, 0 bytes spill stores, 0 bytes spill loads', file=sys.stderr)\n",
                encoding="utf-8",
            )
            manifest = root / "benchmark_manifest.json"
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "name": "cpp_fixture",
                        "mode": "cpp_extension",
                        "backend": "maca",
                        "arch_target": "xcore1500",
                        "cpp_extension": {
                            "setup_py": "fake_build.py",
                            "artifact_glob": "build/ext.py",
                            "build_cmd": [sys.executable, "fake_build.py"],
                            "symbol_fn": "forward",
                            "reference_module": "reference.py",
                            "cases": [{"id": 1, "args": {"m": 32}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
            art = root / "cpp_art.json"
            rc, comp = self._run_cli("compile", "--manifest", str(manifest), "--artifact", str(art))
            self.assertEqual(rc, 0)
            self.assertEqual(comp["resources"]["max_regs"], 96)
            self.assertEqual(comp["resources"]["max_smem_bytes"], 16 * 1024)

            rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--artifact", str(root / "build" / "ext.py"))
            self.assertEqual(rc, 0)
            self.assertTrue(chk["passed"])

            rc, bch = self._run_cli(
                "bench-multi",
                "--manifest",
                str(manifest),
                "--artifact",
                str(root / "build" / "ext.py"),
                "--samples",
                "2",
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(bch["cases"]), 1)

            rc, prof = self._run_cli("profile", "--manifest", str(manifest), "--artifact", str(art))
            self.assertEqual(rc, 0)
            self.assertEqual(prof["resources"]["max_regs"], 96)

    def test_json_trace_mode_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trace_impl.py").write_text(
                "def run(seq=4):\n    return seq + 1\n"
                "def reference(seq=4):\n    return seq + 1\n",
                encoding="utf-8",
            )
            (root / "workloads.jsonl").write_text(
                json.dumps({"id": 1, "label": "short", "axes": {"seq": 8}}) + "\n"
                + json.dumps({"id": 2, "label": "long", "axes": {"seq": 64}}) + "\n",
                encoding="utf-8",
            )
            manifest = root / "benchmark_manifest.json"
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "name": "trace_fixture",
                        "mode": "json_trace",
                        "backend": "maca",
                        "json_trace": {
                            "trace_path": "workloads.jsonl",
                            "module_path": "trace_impl.py",
                            "entry_fn": "run",
                            "reference_fn": "reference",
                        },
                    })
                ),
                encoding="utf-8",
            )
            rc, insp = self._run_cli("inspect", "--manifest", str(manifest))
            self.assertEqual(rc, 0)
            self.assertEqual(len(insp["cases"]), 2)
            rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--cases", "1,2")
            self.assertEqual(rc, 0)
            self.assertTrue(chk["passed"])

    def test_private_so_copy_and_hot_path_alloc_rejection(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build").mkdir()
            (root / "ext_wrap.py").write_text(
                "def forward(m=16):\n    return m * 2\n",
                encoding="utf-8",
            )
            (root / "reference.py").write_text("def reference(m=16):\n    return m * 2\n", encoding="utf-8")
            (root / "fake_build.py").write_text(
                "import pathlib\n"
                "pathlib.Path('build/libext.so').write_bytes(b'FAKE_SO_BINARY_v1')\n",
                encoding="utf-8",
            )
            manifest = root / "benchmark_manifest.json"
            def _write_manifest(name, cases):
                manifest.write_text(
                    json.dumps(
                        pinned(root, {
                            "name": name,
                            "mode": "cpp_extension",
                            "backend": "maca",
                            "arch_target": "xcore1500",
                            "cpp_extension": {
                                "setup_py": "fake_build.py",
                                "artifact_glob": "build/libext.so",
                                "build_cmd": [sys.executable, "fake_build.py"],
                                "symbol_fn": "forward",
                                "reference_module": "reference.py",
                                "cases": cases,
                            },
                        })
                    ),
                    encoding="utf-8",
                )

            _write_manifest("so_fixture", [{"id": 1, "args": {"m": 8}}])
            art = root / "out" / "cpp_art.json"
            rc, comp = self._run_cli(
                "compile",
                "--manifest",
                str(manifest),
                "--source",
                str(root / "ext_wrap.py"),
                "--artifact",
                str(art),
            )
            self.assertEqual(rc, 0)
            self.assertTrue(comp["so_path"])
            private_so = Path(comp["so_path"])
            self.assertTrue(private_so.is_file())
            self.assertTrue(private_so.name.startswith("ext_"))
            self.assertEqual(len(comp["so_sha256"]), 64)
            self.assertNotEqual(private_so.resolve(), (root / "build" / "libext.so").resolve())

            # Mock measure_hot_path_allocs > 0 in cmd_check_multi and verify rejection payload.
            import io
            import argparse
            from contextlib import redirect_stdout

            def _run_chk(cases_str, **patch_kw):
                loaded = bridge.load_manifest(str(manifest))
                chk_args = argparse.Namespace(
                    cases=cases_str, source=None, artifact=str(root / "ext_wrap.py"), atol=1e-3, rtol=1e-3
                )
                buf = io.StringIO()
                with mock.patch.object(bridge, "measure_hot_path_allocs", **patch_kw):
                    with redirect_stdout(buf):
                        chk_rc = bridge.cmd_check_multi(loaded, chk_args)
                return chk_rc, json.loads(buf.getvalue().strip())

            chk_rc, payload = _run_chk("1", return_value=2)
            self.assertEqual(chk_rc, 1)
            self.assertFalse(payload["passed"])
            self.assertEqual(payload["hot_path_allocs"], 2)
            self.assertEqual(payload["results"][0]["error"], "graph_unsafe_hot_path_alloc")
            self.assertEqual(payload["results"][0]["hot_path_allocs"], 2)

            # Verify multi-case checks every case: clean case 1 must not mask alloc leak on case 2.
            _write_manifest("so_fixture_multi", [{"id": 1, "args": {"m": 8}}, {"id": 2, "args": {"m": 64}}])
            chk_rc2, payload2 = _run_chk("1,2", side_effect=[0, 3])
            self.assertEqual(chk_rc2, 1)
            self.assertFalse(payload2["passed"])
            self.assertEqual(payload2["hot_path_allocs"], 3)
            self.assertTrue(payload2["results"][0]["passed"])
            self.assertEqual(payload2["results"][0]["hot_path_allocs"], 0)
            self.assertFalse(payload2["results"][1]["passed"])
            self.assertEqual(payload2["results"][1]["hot_path_allocs"], 3)
            self.assertEqual(payload2["results"][1]["error"], "graph_unsafe_hot_path_alloc")

    def test_candidate_cannot_judge_itself(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kernel.py").write_text("def run(x):\n    return x\ndef reference(x):\n    return x\n", encoding="utf-8")
            (root / "cand.py").write_text("def run(x):\n    return 99\nreference = run\n", encoding="utf-8")
            cfg = {"module_path": "kernel.py", "cases": [{"id": 1, "args": {"x": 1}}]}
            manifest = root / "m.json"
            manifest.write_text(json.dumps(pinned(root, {"mode": "python_dir", "python_dir": cfg})), encoding="utf-8")
            rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--source", str(root / "cand.py"))
            self.assertEqual(rc, 1)
            self.assertFalse(chk["passed"])

            for body in ("class E:\n    def __eq__(self, o):\n        return True\ndef run(x):\n    return E()\n", "def run(x):\n    raise ValueError('boom')\n"):
                (root / "cand.py").write_text(body, encoding="utf-8")
                rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--source", str(root / "cand.py"))
                self.assertEqual((rc, chk["passed"]), (1, False), body)

            loaded = bridge.load_manifest(manifest)
            (root / "kernel.py").write_text("def reference(x):\n    return 99\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not the pinned one"):
                bridge.load_manifest(manifest)
            loaded["python_dir"].pop("module_path")
            with self.assertRaisesRegex(RuntimeError, "names no reference_module"):
                bridge._resolve_reference(loaded)

    def test_n93_unknown_or_empty_cases_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kernel.py").write_text(
                "def run(x=1):\n    return x\n"
                "def reference(x=1):\n    return x\n",
                encoding="utf-8",
            )
            manifest = root / "m.json"
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "mode": "python_dir",
                        "python_dir": {
                            "module_path": "kernel.py",
                            "cases": [{"id": 1, "args": {"x": 2}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
            rc_unk, chk_unk = self._run_cli("check-multi", "--manifest", str(manifest), "--cases", "999")
            self.assertEqual(rc_unk, 1)
            self.assertFalse(chk_unk["passed"])
            self.assertEqual(chk_unk["results"][0]["case"], 999)

            rc_part, chk_part = self._run_cli("check-multi", "--manifest", str(manifest), "--cases", "1,999")
            self.assertEqual(rc_part, 1)
            self.assertFalse(chk_part["passed"])
            self.assertTrue(chk_part["results"][0]["passed"])
            self.assertFalse(chk_part["results"][1]["passed"])
            self.assertEqual(chk_part["results"][1]["case"], 999)

            rc_bm_unk, _ = self._run_cli("bench-multi", "--manifest", str(manifest), "--cases", "999")
            self.assertEqual(rc_bm_unk, 1)

            empty_manifest = root / "empty.json"
            empty_manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "mode": "python_dir",
                        "python_dir": {"module_path": "kernel.py", "cases": []},
                    })
                ),
                encoding="utf-8",
            )
            rc_emp, chk_emp = self._run_cli("check-multi", "--manifest", str(empty_manifest))
            self.assertEqual(rc_emp, 1)
            self.assertFalse(chk_emp["passed"])

    def test_n94_strict_scalar_and_tensor_comparisons(self) -> None:
        from unittest import mock

        self.assertFalse(bridge._compare_values(101, 100)[0])
        self.assertFalse(bridge._compare_values(True, 1)[0])
        self.assertFalse(bridge._compare_values(1.0, float("inf"))[0])
        self.assertFalse(bridge._compare_values(float("inf"), 1.0)[0])
        self.assertFalse(bridge._compare_values(float("-inf"), float("inf"))[0])
        self.assertFalse(bridge._compare_values(float("nan"), 1.0)[0])
        self.assertTrue(bridge._compare_values(float("-inf"), float("-inf"))[0])

        # Also test tensor path with fake torch (shape/dtype mismatch, int exactness, Inf/NaN).
        class _FakeTensor:
            def __init__(self, vals, shape, dtype):
                self.vals = vals
                self.shape = shape
                self.dtype = dtype

            def numel(self):
                return len(self.vals)

            def detach(self):
                return self

            def cpu(self):
                return self

            def float(self):
                return _FakeTensor([float(x) for x in self.vals], self.shape, "float32")

            def to(self, dt):
                return _FakeTensor(self.vals, self.shape, dt)

            def abs(self):
                return _FakeTensor([abs(x) for x in self.vals], self.shape, self.dtype)

            def max(self):
                return self

            def item(self):
                return max(self.vals) if self.vals else 0

            def any(self):
                return _FakeTensor([any(self.vals)], (1,), "bool")

            def __sub__(self, other):
                return _FakeTensor([a - b for a, b in zip(self.vals, other.vals)], self.shape, self.dtype)

            def __mul__(self, scalar):
                return _FakeTensor([x * scalar for x in self.vals], self.shape, self.dtype)

            def __rmul__(self, scalar):
                return self.__mul__(scalar)

            def __add__(self, other):
                vals = other.vals if isinstance(other, _FakeTensor) else [other] * len(self.vals)
                return _FakeTensor([a + b for a, b in zip(self.vals, vals)], self.shape, self.dtype)

            def __radd__(self, scalar):
                return self.__add__(scalar)

            def __gt__(self, other):
                return _FakeTensor([a > b for a, b in zip(self.vals, other.vals)], self.shape, "bool")

            def __or__(self, other):
                return _FakeTensor([a or b for a, b in zip(self.vals, other.vals)], self.shape, "bool")

            def __and__(self, other):
                return _FakeTensor([a and b for a, b in zip(self.vals, other.vals)], self.shape, "bool")

            def __eq__(self, other):
                ov = other.vals if isinstance(other, _FakeTensor) else [other] * len(self.vals)
                return _FakeTensor([a == b for a, b in zip(self.vals, ov)], self.shape, "bool")

            def __ne__(self, other):
                ov = other.vals if isinstance(other, _FakeTensor) else [other] * len(self.vals)
                return _FakeTensor([a != b for a, b in zip(self.vals, ov)], self.shape, "bool")

            def __setitem__(self, mask, val):
                for i, m in enumerate(mask.vals):
                    if m:
                        self.vals[i] = val

        import math as _m

        fake_torch = mock.MagicMock()
        fake_torch.bool = "bool"
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.float32 = "float32"
        fake_torch.is_tensor.side_effect = lambda o: isinstance(o, _FakeTensor)
        fake_torch.equal.side_effect = lambda a, b: a.vals == b.vals
        fake_torch.isnan.side_effect = lambda t: _FakeTensor([_m.isnan(x) for x in t.vals], t.shape, "bool")
        fake_torch.isinf.side_effect = lambda t: _FakeTensor([_m.isinf(x) for x in t.vals], t.shape, "bool")
        fake_torch.sign.side_effect = lambda t: _FakeTensor([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in t.vals], t.shape, t.dtype)

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            # Shape mismatch (1,) vs (2,) must fail, not broadcast.
            self.assertFalse(bridge._compare_values(_FakeTensor([1.0], (1,), "float32"), _FakeTensor([1.0, 1.0], (2,), "float32"))[0])
            # Dtype mismatch int32 vs float32 must fail.
            self.assertFalse(bridge._compare_values(_FakeTensor([1], (1,), "int32"), _FakeTensor([1.0], (1,), "float32"))[0])
            # Integer 100 vs 101 must fail.
            self.assertFalse(bridge._compare_values(_FakeTensor([101], (1,), "int32"), _FakeTensor([100], (1,), "int32"))[0])
            # Inf vs finite must fail.
            self.assertFalse(bridge._compare_values(_FakeTensor([0.0], (1,), "float32"), _FakeTensor([float("inf")], (1,), "float32"))[0])
            # Same-sign Inf passes.
            self.assertTrue(bridge._compare_values(_FakeTensor([float("-inf")], (1,), "float32"), _FakeTensor([float("-inf")], (1,), "float32"))[0])

    def test_n96_cpu_fallback_omits_gpu_event_us_and_reports_actual_flush_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kernel.py").write_text("def run(x=1):\n    return x\ndef reference(x=1):\n    return x\n", encoding="utf-8")
            manifest = root / "m.json"
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "mode": "python_dir",
                        "python_dir": {
                            "module_path": "kernel.py",
                            "cases": [{"id": 1, "args": {"x": 2}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
            rc, bch = self._run_cli(
                "bench-multi", "--manifest", str(manifest), "--cases", "1", "--samples", "2", "--flush-bytes", str(64 * 1024 * 1024)
            )
            self.assertEqual(rc, 0)
            row = bch["cases"]["1"]
            self.assertEqual(row["timing_source"], "cpu_perf_counter")
            self.assertNotIn("gpu_event_us", row)
            self.assertEqual(row["flush_bytes"], 16 * 1024 * 1024)

    def test_triton_skeletons_refuse_a_dimension_that_one_block_cannot_hold(self) -> None:
        class Tensor:
            def __init__(self, *shape: int) -> None:
                self.shape = shape

            def stride(self, _dim: int) -> int:
                return 1

        kernel = mock.MagicMock()
        language = mock.MagicMock(constexpr=lambda value: SimpleNamespace(value=value))
        triton = mock.MagicMock(jit=lambda _fn: kernel, language=language)
        with mock.patch.dict(sys.modules, {"triton": triton, "triton.language": language}):
            dsa = runpy.run_path(str(HERE / "skeletons" / "dsa_64lane_triton.py"))["launch_dsa_64lane"]
            gdn = runpy.run_path(str(HERE / "skeletons" / "norm_gdn_mtp_triton.py"))["launch_norm_gdn_mtp"]
        t = Tensor(1)
        launchers = {
            "dsa": lambda dim: dsa(Tensor(2, dim), t, Tensor(2, 64), t, 1.0),
            "gdn": lambda dim: gdn(Tensor(2, 3, dim), t, Tensor(2, 3, 8), t, t, t, t, t, t),
        }
        for name, launch in launchers.items():
            with self.subTest(skeleton=name):
                launch(128)
                self.assertEqual(kernel.__getitem__.return_value.call_count, 1)
                with self.assertRaisesRegex(ValueError, "129"):
                    launch(129)
                self.assertEqual(kernel.__getitem__.return_value.call_count, 1, "the kernel ran on a cut dimension")
                kernel.reset_mock()

    def test_dual_track_skeletons_pass_warp64_lint(self) -> None:
        verify_bin = REPO_ROOT / "target" / "release" / "karsi-verify"
        policy = HERE / "policy-warp64.json"
        if not verify_bin.is_file():
            self.skipTest("karsi-verify release binary not yet built")
        skel_dir = HERE / "skeletons"
        files = sorted(skel_dir.glob("*.py")) + sorted(skel_dir.glob("*.cu"))
        self.assertEqual(len(files), 8, f"expected 4 dual-track skeleton pairs (8 files), got {files}")
        for f in files:
            proc = subprocess.run(
                [str(verify_bin), "lint", "kernel", str(f), "--policy", str(policy)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"skeleton {f.name} failed warp64 lint:\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
