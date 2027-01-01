from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import c600_prefill_moe_adapter as moe


class TestC600PrefillMoEAdapter(unittest.TestCase):
    def test_check_dispatch_legality(self) -> None:
        self.assertIsNone(moe.check_dispatch_legality("small-auto", 32, 512))
        self.assertIsNone(moe.check_dispatch_legality("packed-G1+packed-G2", 128, 8192))
        self.assertIsNotNone(moe.check_dispatch_legality("packed-G1+packed-G2", 128, 4096))
        self.assertIsNotNone(moe.check_dispatch_legality("range-G1+range-G2", 256, 4096))
        self.assertIsNotNone(moe.check_dispatch_legality("range-G1+range-G2", 64, 1024))
        self.assertIsNone(moe.check_dispatch_legality("range-G1+range-G2", 64, 1024, diagnostic=True))

    def test_plan_rebuild_roles(self) -> None:
        self.assertEqual(moe.plan_rebuild_roles(["csrc/author_g1/csrc/soft_fp8_moe.cu"]), ["author_g1"])
        self.assertEqual(
            moe.plan_rebuild_roles(["csrc/g1_generic/a.cu", "csrc/g2_packed/b.cu"]),
            ["g1_generic", "g2_packed"],
        )
        self.assertEqual(
            moe.plan_rebuild_roles(["csrc/common/g2/generic_device.cuh"]),
            list(moe.DEFAULT_ROLES),
        )

    def test_stage_native_manifest_pins_sha_without_mutating_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base"
            stage_dir = root / "stage"
            built_dir = root / "built"
            base_dir.mkdir()
            built_dir.mkdir()
            a_orig = b"orig-primary"
            b_orig = b"orig-author-g1"
            b_new = b"rebuilt-author-g1-v2"
            (base_dir / "lib_primary.so").write_bytes(a_orig)
            (base_dir / "lib_author.so").write_bytes(b_orig)
            (built_dir / "lib_author.so").write_bytes(b_new)
            sources_json = root / "SOURCES.json"
            sources_json.write_text(json.dumps({
                "modules": {
                    "primary": {"file": "native/lib_primary.so", "bytes": len(a_orig), "sha256": hashlib.sha256(a_orig).hexdigest()},
                    "author_g1": {"file": "native/lib_author.so", "bytes": len(b_orig), "sha256": hashlib.sha256(b_orig).hexdigest()},
                }
            }), encoding="utf-8")
            out_manifest = moe.stage_native_manifest(
                base_dir,
                sources_json,
                {"author_g1": built_dir / "lib_author.so"},
                stage_dir,
            )
            doc = json.loads(out_manifest.read_text(encoding="utf-8"))
            self.assertEqual(doc["modules"]["primary"]["bytes"], len(a_orig))
            self.assertEqual(doc["modules"]["author_g1"]["bytes"], len(b_new))
            self.assertEqual(doc["modules"]["author_g1"]["sha256"], hashlib.sha256(b_new).hexdigest())
            self.assertEqual((base_dir / "lib_author.so").read_bytes(), b_orig)

    def test_extract_moe_resource_usage(self) -> None:
        log = """
Function properties for moe_g2_m32_kernel:
0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
maca info : Used 124 MTregisters, 24 STregisters, 32768 bytes shared mem, staticMaxWarps: 4
Function properties for moe_g1_m128_kernel:
16 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
maca info : Used 252 MTregisters, 28 STregisters, 66560 bytes shared mem, staticMaxWarps: 2
"""
        items = moe.extract_moe_resource_usage(log)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["kernel"], "moe_g2_m32_kernel")
        self.assertTrue(items[0]["two_cta_eligible"])
        self.assertEqual(items[0]["static_max_warps"], 4)
        self.assertEqual(items[1]["kernel"], "moe_g1_m128_kernel")
        self.assertFalse(items[1]["two_cta_eligible"])
        self.assertEqual(items[1]["spill_bytes"], 64)
        self.assertEqual(items[1]["shared_bytes"], 66560)

    def test_verify_moe_qa_report(self) -> None:
        good = {
            "cases": {
                "512": {"finite": True, "relative_l2": 0.0012, "cosine": 0.99998, "graph": {"passed": True, "bitwise_equal": True}},
                "8192": {"finite": True, "relative_l2": 0.0021, "cosine": 0.99995, "graph": {"passed": True, "bitwise_equal": True}},
            }
        }
        self.assertTrue(moe.verify_moe_qa_report(good, [512, 8192])["passed"])
        bad_graph = {
            "cases": {
                "512": {"finite": True, "relative_l2": 0.0012, "cosine": 0.99998, "graph": {"passed": True, "bitwise_equal": False}},
            }
        }
        res = moe.verify_moe_qa_report(bad_graph, [512])
        self.assertFalse(res["passed"])
        self.assertTrue(any("bitwise_equal" in f for f in res["failures"]))

    def test_cli_inspect_and_compile_passthrough(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = moe.main(["inspect", "--cases", ""])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["smoke_cases"], list(moe.SMOKE_CASE_IDS))
        self.assertEqual(len(doc["cases"]), 4)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "cand.cu"
            dst = Path(td) / "out.cu"
            src.write_text("__global__ void k() {}\n", encoding="utf-8")
            self.assertEqual(moe.main(["compile", "--source", str(src), "--artifact", str(dst)]), 0)
            self.assertEqual(dst.read_text(encoding="utf-8"), "__global__ void k() {}\n")

    def test_cli_compile_bench_and_check_with_host_cmds(self) -> None:
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "cand.cu"
            art = root / "cand.bin"
            src.write_text("__global__ void k() {}\n", encoding="utf-8")
            build_py = root / "fake_build.py"
            build_py.write_text(
                "import os, shutil, sys\n"
                "assert 'OPENAI_API_KEY' not in os.environ\n"
                "shutil.copy2(os.environ['KARSI_CAND_SOURCE'], os.environ['KARSI_CAND_ARTIFACT'])\n"
                "sys.stderr.write('Function properties for moe_g2_m32_kernel:\\n"
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\\n"
                "maca info : Used 120 MTregisters, 24 STregisters, 32768 bytes shared mem, staticMaxWarps: 4\\n')\n",
                encoding="utf-8",
            )
            bench_py = root / "fake_bench.py"
            bench_py.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "assert 'OPENAI_API_KEY' not in os.environ\n"
                "args = sys.argv[1:]\n"
                "out = Path(args[args.index('--output') + 1])\n"
                "bi = args.index('--batches') + 1\n"
                "batches = []\n"
                "while bi < len(args) and not args[bi].startswith('--'):\n"
                "    batches.append(args[bi]); bi += 1\n"
                "if '--accuracy' in args:\n"
                "    doc = {'cases': {b: {'finite': True, 'relative_l2': 0.001, 'cosine': 0.99999, 'graph': {'passed': True, 'bitwise_equal': True}} for b in batches}}\n"
                "else:\n"
                "    doc = {'cases': {b: {'samples_us': [100.0, 102.0], 'subkernels': [{'name': 'moe_up_gate', 'duration_us': 64.0}, {'name': 'moe_down', 'duration_us': 36.0}]} for b in batches}}\n"
                "out.write_text(json.dumps(doc), encoding='utf-8')\n",
                encoding="utf-8",
            )
            env_patch = {
                "OPENAI_API_KEY": "sk-sentinel-must-strip",
                "C600_MOE_BUILD_CMD": f"{sys.executable} {build_py}",
                "C600_MOE_BENCH_CMD": f"{sys.executable} {bench_py}",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                self.assertEqual(moe.main(["compile", "--source", str(src), "--artifact", str(art)]), 0)
                chk_buf = io.StringIO()
                with redirect_stdout(chk_buf):
                    self.assertEqual(moe.main(["check-multi", "--artifact", str(art), "--cases", "1,10"]), 0)
                self.assertTrue(json.loads(chk_buf.getvalue())["passed"])

                bm_buf = io.StringIO()
                with redirect_stdout(bm_buf):
                    self.assertEqual(moe.main(["bench-multi", "--artifact", str(art), "--cases", "1,10"]), 0)
                bm_doc = json.loads(bm_buf.getvalue())
                self.assertEqual(sorted(bm_doc["cases"].keys()), ["1", "10"])
                self.assertEqual(bm_doc["cases"]["1"]["samples_us"], [100.0, 102.0])
                self.assertEqual(bm_doc["cases"]["1"]["n_regs"], 120)

                bs_buf = io.StringIO()
                with redirect_stdout(bs_buf):
                    self.assertEqual(moe.main(["bench-single", "--artifact", str(art), "--case", "1"]), 0)
                bs_doc = json.loads(bs_buf.getvalue())
                self.assertEqual(bs_doc["samples_us"], [100.0, 102.0])

                cache_dir = root / "moe_prof_cache"
                pr_buf = io.StringIO()
                with redirect_stdout(pr_buf):
                    self.assertEqual(moe.main(["profile", "--source", str(src), "--case", "10", "--cache-dir", str(cache_dir)]), 0)
                pr_out = pr_buf.getvalue()
                self.assertIn("hotspots: moe_up_gate=64.0% (64.0us), moe_down=36.0% (36.0us)", pr_out)
                self.assertIn("moe_g2_m32_kernel(mtreg=120", pr_out)
                self.assertTrue((cache_dir / "candidate.dlink-asm").is_file())

                def traffic_mb(*flags: str) -> float:
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        self.assertEqual(moe.main(["profile", "--artifact", str(art), "--case", "10", *flags]), 0)
                    return float(buf.getvalue().split("~")[2].split("MB")[0])

                # The estimate follows the workload of the campaign.
                uniform = traffic_mb()
                self.assertAlmostEqual(traffic_mb("--preset", "ds_fp8_block_scale_moe_h7168") / uniform, 7168 / 6144, delta=0.02)
                self.assertLess(traffic_mb("--routing-profile", "zipf", "--zipf-alpha", "1.35"), uniform)

    def test_zipf_routing_profile_and_graph_capture_sync_gate(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = moe.main(["inspect", "--cases", "1", "--routing-profile", "zipf", "--zipf-alpha", "1.35", "--preset", "ds_fp8_block_scale_moe_h7168"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["routing_profile"], "zipf")
        self.assertEqual(doc["cases"][0]["hidden_size"], 7168)
        self.assertGreaterEqual(doc["cases"][0]["routing"]["empty_experts"], 64)
        self.assertGreater(doc["cases"][0]["routing"]["imbalance_ratio"], 3.0)

        with self.assertRaises(ValueError):
            moe.validate_routing_profile("zipf", 0.5)

        sync_bad = {
            "cases": {
                "512": {
                    "finite": True,
                    "relative_l2": 0.001,
                    "cosine": 0.99999,
                    "graph": {"passed": True, "bitwise_equal": True, "sync_violation": True},
                }
            }
        }
        res = moe.verify_moe_qa_report(sync_bad, [512], require_zero_host_sync=True)
        self.assertFalse(res["passed"])
        self.assertEqual(res["error_stage"], "graph_capture")


if __name__ == "__main__":
    unittest.main()
