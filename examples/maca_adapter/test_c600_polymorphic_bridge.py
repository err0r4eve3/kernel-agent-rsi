"""Tests for the three-mode C600 polymorphic bridge and dual-track Wave64 skeletons."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "name": "so_fixture",
                        "mode": "cpp_extension",
                        "backend": "maca",
                        "arch_target": "xcore1500",
                        "cpp_extension": {
                            "setup_py": "fake_build.py",
                            "artifact_glob": "build/libext.so",
                            "build_cmd": [sys.executable, "fake_build.py"],
                            "symbol_fn": "forward",
                            "reference_module": "reference.py",
                            "cases": [{"id": 1, "args": {"m": 8}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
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

            loaded = bridge.load_manifest(str(manifest))
            chk_args = argparse.Namespace(
                cases="1",
                source=None,
                artifact=str(root / "ext_wrap.py"),
                atol=1e-3,
                rtol=1e-3,
            )
            buf = io.StringIO()
            with mock.patch.object(bridge, "measure_hot_path_allocs", return_value=2):
                with redirect_stdout(buf):
                    chk_rc = bridge.cmd_check_multi(loaded, chk_args)
            self.assertEqual(chk_rc, 1)
            payload = json.loads(buf.getvalue().strip())
            self.assertFalse(payload["passed"])
            self.assertEqual(payload["hot_path_allocs"], 2)
            self.assertEqual(payload["results"][0]["error"], "graph_unsafe_hot_path_alloc")
            self.assertEqual(payload["results"][0]["hot_path_allocs"], 2)

            # Verify multi-case checks every case: clean case 1 must not mask alloc leak on case 2.
            manifest.write_text(
                json.dumps(
                    pinned(root, {
                        "name": "so_fixture_multi",
                        "mode": "cpp_extension",
                        "backend": "maca",
                        "arch_target": "xcore1500",
                        "cpp_extension": {
                            "setup_py": "fake_build.py",
                            "artifact_glob": "build/libext.so",
                            "build_cmd": [sys.executable, "fake_build.py"],
                            "symbol_fn": "forward",
                            "reference_module": "reference.py",
                            "cases": [{"id": 1, "args": {"m": 8}}, {"id": 2, "args": {"m": 64}}],
                        },
                    })
                ),
                encoding="utf-8",
            )
            loaded_multi = bridge.load_manifest(str(manifest))
            chk_multi_args = argparse.Namespace(
                cases="1,2",
                source=None,
                artifact=str(root / "ext_wrap.py"),
                atol=1e-3,
                rtol=1e-3,
            )
            buf2 = io.StringIO()
            with mock.patch.object(bridge, "measure_hot_path_allocs", side_effect=[0, 3]):
                with redirect_stdout(buf2):
                    chk_rc2 = bridge.cmd_check_multi(loaded_multi, chk_multi_args)
            self.assertEqual(chk_rc2, 1)
            payload2 = json.loads(buf2.getvalue().strip())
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
