"""Tests for the three-mode C600 polymorphic bridge and dual-track Wave64 skeletons."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import c600_polymorphic_bridge as bridge  # noqa: E402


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
                    {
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
                    }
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
            self.assertEqual(len(bch["results"]), 1)

    def test_cpp_extension_mode_contract_with_dlink_asm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build").mkdir()
            (root / "ext_wrap.py").write_text(
                "def forward(m=16):\n    return m * 2\n",
                encoding="utf-8",
            )
            (root / "fake_build.py").write_text(
                "import shutil, sys\n"
                "shutil.copy2('ext_wrap.py', 'build/ext.py')\n"
                "print('maca info : Used 96 MTregisters, 32 STregisters, 16 KiB WSM, 0 bytes spill stores, 0 bytes spill loads', file=sys.stderr)\n",
                encoding="utf-8",
            )
            manifest = root / "benchmark_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "cpp_fixture",
                        "mode": "cpp_extension",
                        "backend": "maca",
                        "arch_target": "xcore1500",
                        "cpp_extension": {
                            "setup_py": "fake_build.py",
                            "artifact_glob": "build/ext.py",
                            "build_cmd": [sys.executable, "fake_build.py"],
                            "symbol_fn": "forward",
                            "cases": [{"id": 1, "args": {"m": 32}}],
                        },
                    }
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
            self.assertEqual(len(bch["results"]), 1)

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
                    {
                        "name": "trace_fixture",
                        "mode": "json_trace",
                        "backend": "maca",
                        "json_trace": {
                            "trace_path": "workloads.jsonl",
                            "module_path": "trace_impl.py",
                            "entry_fn": "run",
                            "reference_fn": "reference",
                        },
                    }
                ),
                encoding="utf-8",
            )
            rc, insp = self._run_cli("inspect", "--manifest", str(manifest))
            self.assertEqual(rc, 0)
            self.assertEqual(len(insp["cases"]), 2)
            rc, chk = self._run_cli("check-multi", "--manifest", str(manifest), "--cases", "1,2")
            self.assertEqual(rc, 0)
            self.assertTrue(chk["passed"])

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
