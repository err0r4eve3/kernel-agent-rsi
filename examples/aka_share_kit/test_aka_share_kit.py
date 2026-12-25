from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aka_rsi_kit as kit
import aka_t0_lint as lint


class _FakeStorage:
    def __init__(self, ptr: int) -> None:
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    def __init__(self, ptr: int, shape: tuple[int, ...], stride: tuple[int, ...], dtype: str = "bf16", elem_size: int = 2) -> None:
        self._storage = _FakeStorage(ptr)
        self.shape = shape
        self._stride = stride
        self.dtype = dtype
        self._elem_size = elem_size

    def untyped_storage(self) -> _FakeStorage:
        return self._storage

    def storage_offset(self) -> int:
        return 0

    def element_size(self) -> int:
        return self._elem_size

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def stride(self) -> tuple[int, ...]:
        return self._stride


class TestAKAT0Lint(unittest.TestCase):
    def test_catches_non_constexpr_global_in_triton_jit(self) -> None:
        bad = """
import triton
import triton.language as tl

_LOG2E = 1.44269504

@triton.jit
def k(x_ptr):
    y = tl.exp2(x_ptr * _LOG2E)
"""
        res = lint.lint_kernel_source(bad, arch="gfx1100")
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["rule_id"] == "AKA-KP21A" for d in res["diagnostics"]))

        good = bad.replace("_LOG2E = 1.44269504", "_LOG2E = tl.constexpr(1.44269504)")
        res_ok = lint.lint_kernel_source(good, arch="gfx1100")
        self.assertTrue(res_ok["passed"], res_ok["diagnostics"])

    def test_catches_cross_arch_ptx_wave64_mask_route_and_sync(self) -> None:
        ptx = """
import triton.language as tl
@triton.jit
def k(x):
    return tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
"""
        self.assertTrue(any(d["rule_id"] == "AKA-KP19" for d in lint.lint_kernel_source(ptx, arch="gfx1100")["diagnostics"]))
        self.assertTrue(lint.lint_kernel_source(ptx, arch="sm_80")["passed"])

        wave = "mask = 0xFFFFFFFF\n"
        self.assertTrue(any(d["rule_id"] == "AKA-KP11" for d in lint.lint_kernel_source(wave, arch="maca")["diagnostics"]))
        self.assertTrue(lint.lint_kernel_source(wave, arch="sm_80")["passed"])

        route = "ROUTE = {(1, 128): 1, (2, 128): 2, (4, 128): 4}\n"
        self.assertTrue(any(d["rule_id"] == "AKA-ROUTE" for d in lint.lint_kernel_source(route, arch="gfx1100")["diagnostics"]))

        sync = "def f(x):\n    return x.item()\n"
        self.assertTrue(any(d["rule_id"] == "AKA-KP09" for d in lint.lint_kernel_source(sync, arch="gfx1100")["diagnostics"]))

    def test_require_triton_delegation_and_stuck_breaker(self) -> None:
        fake = """
import torch.nn as nn
import torch.nn.functional as F
class Model(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)
"""
        res = lint.lint_kernel_source(fake, arch="gfx1100", require_triton=True)
        self.assertFalse(res["passed"])
        self.assertTrue(any(d["rule_id"] == "AKA-KP21B" for d in res["diagnostics"]))

        with tempfile.TemporaryDirectory() as td:
            hist = Path(td) / "hist.jsonl"
            s1 = "import triton\nimport triton.language as tl\n@triton.jit\ndef k1(p): pass\n"
            s2 = "import triton\nimport triton.language as tl\n@triton.jit\ndef k2(p): pass\n"
            r1 = lint.lint_kernel_source(s1, history_file=hist, record_history=True)
            self.assertTrue(r1["passed"])
            r_dup = lint.lint_kernel_source(s1 + "# comment only\n", history_file=hist, record_history=True)
            self.assertTrue(r_dup["stuck"])
            r2 = lint.lint_kernel_source(s2, history_file=hist, record_history=True)
            self.assertTrue(r2["passed"])
            r_abab = lint.lint_kernel_source(s1, history_file=hist, record_history=True)
            self.assertTrue(r_abab["stuck"])

    def test_zero_false_positives_on_repo_candidates(self) -> None:
        cand_dir = REPO_ROOT / "examples" / "flashinfer_trace_adapter" / "candidates"
        if not cand_dir.is_dir():
            return
        for py in sorted(cand_dir.glob("*.py")):
            res = lint.lint_kernel_source(py.read_text(encoding="utf-8"), arch="sm_80")
            self.assertTrue(res["passed"], f"false positive on {py.name}: {res['diagnostics']}")


class TestAKARSIKit(unittest.TestCase):
    def test_eval_guards(self) -> None:
        self.assertEqual(kit.power_of_two_fullscale_divisor(0.5, is_low_precision=True), 1.0)
        self.assertEqual(kit.power_of_two_fullscale_divisor(12.0, is_low_precision=True), 16.0)
        self.assertEqual(kit.power_of_two_fullscale_divisor(32.0, is_low_precision=False), 1.0)
        self.assertEqual(kit.power_of_two_fullscale_divisor(120.0, is_low_precision=False), 128.0)

        inp = _FakeTensor(1000, (16,), (1,))
        ref = _FakeTensor(2000, (16,), (1,))
        alias = _FakeTensor(1010, (16,), (1,))
        bad_stride = _FakeTensor(3000, (16,), (2,))
        good = _FakeTensor(4000, (16,), (1,))

        self.assertTrue(any("storage_overlap" in e for e in kit.check_storage_and_layout(alias, [inp], ref)))
        self.assertTrue(any("stride" in e for e in kit.check_storage_and_layout(bad_stride, [inp], ref)))
        self.assertEqual(kit.check_storage_and_layout(good, [inp], ref), [])

        self.assertEqual(kit.abba_round_schedule(2), [0, 1, 1, 0, 0, 1, 1, 0])
        self.assertEqual(kit.recommended_l2_flush_bytes(64 * 1024 * 1024), 256 * 1024 * 1024)
        self.assertEqual(kit.recommended_l2_flush_bytes(1024 * 1024), 8 * 1024 * 1024)

    def test_export_wiki_query_veto_and_bundle(self) -> None:
        curated = REPO_ROOT / "kb" / "curated"
        with tempfile.TemporaryDirectory() as td:
            out_wiki = Path(td) / "wiki"
            written = kit.export_wiki_dir(curated, out_wiki)
            self.assertGreaterEqual(len(written), 10)
            for p in written:
                rec = json.loads(p.read_text(encoding="utf-8"))
                self.assertEqual(rec["schema"], "clean-1.3")
                self.assertEqual(rec["evidence"]["raw"], {})

            # Signal veto: dual-bf16 card blocked on generic draft query, unlocked with precision_fail.
            hits_no_sig = kit.query_kb(REPO_ROOT / "kb", "bf16 attention mma tl.dot", arch="gfx1100", stage="draft", limit=5)
            self.assertFalse(any("dual-bf16" in h["id"] for h in hits_no_sig), hits_no_sig)
            hits_with_sig = kit.query_kb(
                REPO_ROOT / "kb",
                "bf16 attention mma tl.dot",
                arch="gfx1100",
                stage="refine",
                signals=["precision_fail"],
                limit=5,
            )
            self.assertTrue(any("dual-bf16" in h["id"] for h in hits_with_sig), hits_with_sig)

            stage, tar_path = kit.build_share_bundle(REPO_ROOT, Path(td) / "dist")
            self.assertTrue((stage / "SHA256SUMS").is_file())
            self.assertTrue(tar_path.is_file())


if __name__ == "__main__":
    unittest.main()
