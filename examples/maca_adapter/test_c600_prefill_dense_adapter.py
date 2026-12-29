from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import c600_prefill_dense_adapter as adp
from c600_host import strip_eval_secrets


def _f32_to_bf16_u16(x: float) -> int:
    raw = struct.unpack("<I", struct.pack("<f", x))[0]
    return (raw >> 16) & 0xFFFF


class TestC600PrefillDenseAdapter(unittest.TestCase):
    def test_smoke_covers_all_three_dispatch_routes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = adp.main(["inspect", "--cases", ""])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertTrue(doc["available"])
        routes = {c["route"] for c in doc["cases"]}
        self.assertEqual(routes, {"byteperm", "bring2", "qkv_native"})

    def test_root_anchor_bf16_drift_and_secret_strip(self) -> None:
        root = [_f32_to_bf16_u16(float(i + 1)) for i in range(64)]
        good = list(root)
        bad = [_f32_to_bf16_u16(float(i + 1) * 1.05) for i in range(64)]
        self.assertTrue(adp.check_root_anchor_bf16_drift(root, good)["passed"])
        self.assertFalse(adp.check_root_anchor_bf16_drift(root, bad)["passed"])

        cleaned = strip_eval_secrets({
            "PATH": "/usr/bin",
            "LITELLM_API_KEY": "dummy",
            "OPENAI_SECRET": "dummy",
            "MACA_VISIBLE_DEVICES": "0",
        })
        self.assertIn("MACA_VISIBLE_DEVICES", cleaned)
        self.assertNotIn("LITELLM_API_KEY", cleaned)
        self.assertNotIn("OPENAI_SECRET", cleaned)

    def test_resource_summary_and_safetensors_slice_verify(self) -> None:
        log = "Function properties for k: 16 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads\nMTregisters=112, group_segment_fixed_size: 32768\n"
        res = adp.extract_maca_resource_summary(log)
        self.assertEqual(res, {"n_regs": 112, "n_spills": 48, "shared_bytes": 32768})

        payload = bytes(range(16))
        header = json.dumps({
            "layer.weight": {"dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]}
        }).encode("utf-8")
        want_slice = payload[4:6] + payload[8:10]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "w.safetensors"
            p.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            n = adp.verify_safetensors_slices(p, [{
                "key": "layer.weight",
                "offsets": [1, 0],
                "shape": [2, 2],
                "sha256": hashlib.sha256(want_slice).hexdigest(),
            }])
            self.assertEqual(n, 1)

    def test_probe_session_resume(self) -> None:
        state: dict[str, str] = {}

        def good_runner(args: list[str], ctx: dict[str, str]) -> dict[str, str]:
            if args[0] == "turn1":
                Path(args[1]).write_text("C600_OK\n", encoding="utf-8")
                state["tid"] = "00000000-0000-0000-0000-000000000042"
                state["marker"] = ctx["marker"]
                return {"thread_id": state["tid"]}
            return {"thread_id": args[1], "summary": f"closed with {state['marker']}"}

        ok = adp.probe_session_resume(good_runner, marker="EP-abc123")
        self.assertTrue(ok["passed"], ok)

        def drifted_runner(args: list[str], ctx: dict[str, str]) -> dict[str, str]:
            if args[0] == "turn1":
                Path(args[1]).write_text("C600_OK\n", encoding="utf-8")
                return {"thread_id": "tid-1"}
            return {"thread_id": "tid-2", "summary": ctx["marker"]}

        bad = adp.probe_session_resume(drifted_runner, marker="EP-abc123")
        self.assertFalse(bad["passed"])

    def test_check_multi_and_bench_multi_mock_cli(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            artifact = td_path / "cand.so"
            artifact.write_bytes(b"bin")
            artifact.with_suffix(".so.resources.json").write_text(
                json.dumps({"n_regs": 96, "n_spills": 0, "shared_bytes": 16384}), encoding="utf-8"
            )
            mock_py = td_path / "mock_bench.py"
            mock_py.write_text(
                """import json, sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index("--output") + 1])
cases = []
i = args.index("--cases") + 1
while i < len(args) and not args[i].startswith("--"):
    cases.append(args[i]); i += 1
if "--accuracy" in args:
    rows = [{"case": c, "passed": True, "graph": {"soft_fp8": {"replays": 8, "bitwise_equal": True}}} for c in cases]
    out.write_text(json.dumps({"passed": True, "rows": rows}))
else:
    n_k = 2 if args[0] == "two_kernels" else 1
    rows = []
    for c in cases:
        calls = [{"kernels": [{"duration_us": 100.0}] * n_k} for _ in range(12)]
        rows.append({"case": c, "kernel_sum": {"soft_fp8": {"calls": calls, "mean_kernel_sum_ms": 0.1}}})
    out.write_text(json.dumps({"passed": True, "rows": rows}))
""",
                encoding="utf-8",
            )
            old_cmd = os.environ.get("C600_BENCH_CMD")
            try:
                os.environ["C600_BENCH_CMD"] = f"{sys.executable} {mock_py}"
                self.assertEqual(adp.main(["check-multi", "--artifact", str(artifact), "--cases", "4,2,7"]), 0)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = adp.main(["bench-multi", "--artifact", str(artifact), "--cases", "4,2,7"])
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["cases"]["4"]["n_regs"], 96)
                self.assertEqual(len(parsed["cases"]["2"]["samples_us"]), 12)

                buf_s = io.StringIO()
                with redirect_stdout(buf_s):
                    rc_s = adp.main(["bench-single", "--artifact", str(artifact), "--case", "4"])
                self.assertEqual(rc_s, 0)
                parsed_s = json.loads(buf_s.getvalue())
                self.assertEqual(parsed_s["n_regs"], 96)
                self.assertEqual(len(parsed_s["samples_us"]), 12)

                # Reject non-fused 2-kernel calls in bench-multi, while profile decomposes their hotspot % shares and exports dlink-asm.
                os.environ["C600_BENCH_CMD"] = f"{sys.executable} {mock_py} two_kernels"
                self.assertNotEqual(adp.main(["bench-multi", "--artifact", str(artifact), "--cases", "4"]), 0)

                src_cu = td_path / "cand_src.cu"
                src_cu.write_text("__global__ void fused_dense_k() {}\n", encoding="utf-8")
                cache_dir = td_path / "prof_cache"
                fake_build = td_path / "fake_dense_build.py"
                fake_build.write_text(
                    "import os, shutil, sys\n"
                    "shutil.copy2(os.environ['KARSI_CAND_SOURCE'], os.environ['KARSI_CAND_ARTIFACT'])\n"
                    "sys.stderr.write('maca info : Used 104 MTregisters, 0 bytes spill stores, 16384 bytes shared mem\\n')\n",
                    encoding="utf-8",
                )
                old_build = os.environ.get("C600_BUILD_CMD")
                try:
                    os.environ["C600_BUILD_CMD"] = f"{sys.executable} {fake_build}"
                    buf_p = io.StringIO()
                    with redirect_stdout(buf_p):
                        rc_p = adp.main(["profile", "--source", str(src_cu), "--case", "4", "--cache-dir", str(cache_dir)])
                    self.assertEqual(rc_p, 0)
                    prof_out = buf_p.getvalue()
                    self.assertIn("hotspots:", prof_out)
                    self.assertIn("n_regs=104", prof_out)
                    self.assertTrue((cache_dir / "candidate.dlink-asm").is_file())
                finally:
                    if old_build is None:
                        os.environ.pop("C600_BUILD_CMD", None)
                    else:
                        os.environ["C600_BUILD_CMD"] = old_build

                # --check-graph-capture rejects sync_violation / mutated_replay_verified=False and accepts clean Graph8.
                from contextlib import redirect_stderr

                gc_mock_py = td_path / "gc_mock_bench.py"
                gc_mock_py.write_text(
                    "import json, os, sys\nfrom pathlib import Path\n"
                    "args = sys.argv[1:]\n"
                    "mode = args[0]\n"
                    "out = Path(args[args.index('--output') + 1])\n"
                    "if os.environ.get('KARSI_CHECK_GRAPH_CAPTURE') != '1':\n"
                    "    sys.stderr.write('MOCK_ENV_MISSING_GRAPH_CAPTURE\\n')\n"
                    "    sys.exit(9)\n"
                    "graph = {'replays': 8, 'bitwise_equal': True}\n"
                    "if mode == 'sync_violation':\n"
                    "    graph['sync_violation'] = True\n"
                    "elif mode == 'mutated_replay_false':\n"
                    "    graph['mutated_replay_verified'] = False\n"
                    "elif mode == 'clean':\n"
                    "    graph.update({'sync_violation': False, 'zero_host_sync': True, 'mutated_replay_verified': True})\n"
                    "out.write_text(json.dumps({'passed': True, 'rows': [{'case': 'qb-T768', 'passed': True, 'graph': {'soft_fp8': graph}}]}))\n",
                    encoding="utf-8",
                )
                for mode, want_substr in (
                    ("sync_violation", "host sync violation"),
                    ("mutated_replay_false", "mutated-input copy_ replay failed"),
                ):
                    os.environ["C600_BENCH_CMD"] = f"{sys.executable} {gc_mock_py} {mode}"
                    err_buf = io.StringIO()
                    with redirect_stderr(err_buf):
                        rc_gc = adp.main(["check-multi", "--artifact", str(artifact), "--cases", "4", "--check-graph-capture"])
                    self.assertEqual(rc_gc, 1, f"mode={mode} stderr={err_buf.getvalue()!r}")
                    self.assertNotIn("MOCK_ENV_MISSING_GRAPH_CAPTURE", err_buf.getvalue())
                    self.assertIn("graph_capture:", err_buf.getvalue())
                    self.assertIn(want_substr, err_buf.getvalue())

                os.environ["C600_BENCH_CMD"] = f"{sys.executable} {gc_mock_py} clean"
                err_clean = io.StringIO()
                with redirect_stderr(err_clean):
                    rc_clean = adp.main(["check-multi", "--artifact", str(artifact), "--cases", "4", "--check-graph-capture"])
                self.assertEqual(rc_clean, 0, f"clean Graph8 rejected: {err_clean.getvalue()!r}")

                # Item #18: slicing 12->10 keeps pre_call_flushes consistent with flush proof.
                slice_py = td_path / "slice_bench.py"
                slice_py.write_text(
                    "import json, os, sys\nfrom pathlib import Path\n"
                    "args = sys.argv[1:]\n"
                    "mode = args[0]\n"
                    "out = Path(args[args.index('--output') + 1])\n"
                    "assert os.environ.get('KARSI_BENCH_SAMPLES') == '10'\n"
                    "calls = [{'kernels': [{'duration_us': 50.0 + i}]} for i in range(12)]\n"
                    "if mode == 'per_call':\n"
                    "    for i, c in enumerate(calls):\n"
                    "        c['pre_call_flushed'] = (i % 2 == 0)\n"
                    "    soft = {'calls': calls}\n"
                    "elif mode == 'all_flushed':\n"
                    "    soft = {'calls': calls, 'pre_call_flushes': 12}\n"
                    "elif mode == 'partial_10':\n"
                    "    soft = {'calls': calls, 'pre_call_flushes': 10}\n"
                    "else:\n"
                    "    soft = {'calls': calls, 'pre_call_flushes': 5}\n"
                    "out.write_text(json.dumps({'passed': True, 'rows': [{'case': 'qb-T768', 'kernel_sum': {'soft_fp8': soft}}]}))\n",
                    encoding="utf-8",
                )
                for mode, want_flushes in (("per_call", 5), ("all_flushed", 10), ("partial_10", 8), ("partial", 3)):
                    os.environ["C600_BENCH_CMD"] = f"{sys.executable} {slice_py} {mode}"
                    buf_sl = io.StringIO()
                    with redirect_stdout(buf_sl):
                        rc_sl = adp.main(["bench-multi", "--artifact", str(artifact), "--cases", "4", "--samples", "10"])
                    self.assertEqual(rc_sl, 0)
                    entry = json.loads(buf_sl.getvalue())["cases"]["4"]
                    self.assertEqual(len(entry["samples_us"]), 10)
                    self.assertEqual(entry["pre_call_flushes"], want_flushes)
            finally:
                if old_cmd is None:
                    os.environ.pop("C600_BENCH_CMD", None)
                else:
                    os.environ["C600_BENCH_CMD"] = old_cmd


if __name__ == "__main__":
    unittest.main()
