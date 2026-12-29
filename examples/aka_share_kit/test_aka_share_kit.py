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

        fake_with_unused_jit = """
import triton
import torch.nn as nn
import torch.nn.functional as F

@triton.jit
def unused_kernel(x_ptr):
    pass

class Model(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)
"""
        res_delegated = lint.lint_kernel_source(fake_with_unused_jit, arch="gfx1100", require_triton=True)
        self.assertFalse(res_delegated["passed"])
        self.assertTrue(
            any(
                d["rule_id"] == "AKA-KP21B" and "delegates to" in d["message"]
                for d in res_delegated["diagnostics"]
            ),
            f"expected AKA-KP21B delegation rejection even when @triton.jit exists, got {res_delegated['diagnostics']}",
        )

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
        self.assertTrue(cand_dir.is_dir(), f"missing candidate fixtures dir: {cand_dir}")
        candidates = sorted(cand_dir.glob("*.py"))
        self.assertGreaterEqual(len(candidates), 5, f"expected >=5 candidate fixtures in {cand_dir}, got {len(candidates)}")
        for py in candidates:
            res = lint.lint_kernel_source(py.read_text(encoding="utf-8"), arch="sm_80")
            self.assertTrue(res["passed"], f"false positive on {py.name}: {res['diagnostics']}")

    def test_maca_cpp_kp29_kp30_kp31(self) -> None:
        bad_cu = """
__global__ __launch_bounds__(512, 2) void k(const void* p) {
    UINT4 LoadBuffer[2][8];
    int cur = ks & 1;
    LoadBuffer[cur][0] = LDG_B128_NO_PREDICATOR(p);
    __builtin_mxc_arrive_gvmcnt(8);
}
"""
        res = lint.lint_kernel_source(bad_cu, arch="xcore1500", path_label="moe.cu")
        rules = {d["rule_id"] for d in res["diagnostics"]}
        self.assertFalse(res["passed"])
        self.assertTrue({"KP29", "KP30", "KP31"}.issubset(rules), f"got rules={rules}")

        ok_cu = """
__global__ __launch_bounds__(512) void k_ok(const void* p) {
    UINT4 LoadBuffer[2][8];
    #pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        LoadBuffer[stage][0] = LDG_B128_NO_PREDICATOR(p);
    }
    STOP_REORDERING();
    __builtin_mxc_arrive_gvmcnt(8);
    STOP_REORDERING();
}
"""
        res_ok = lint.lint_kernel_source(ok_cu, arch="xcore1500", path_label="moe.cu")
        self.assertTrue(res_ok["passed"], res_ok["diagnostics"])
        self.assertEqual(res_ok["diagnostics"], [])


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
                if rec["evidence"]["raw"]:
                    self.assertEqual(rec["evidence"]["summary"]["confidence"], "measured")
                else:
                    self.assertEqual(rec["evidence"]["raw"], {})
                    self.assertNotEqual(rec["evidence"]["summary"]["confidence"], "measured")

            # N50: anti-strategy export must not fabricate verification/attribution or claim measured without raw evidence.
            short_card = {
                "wiki_id": "karsi::generic.triton.short-flat-card",
                "type": "anti-strategy",
                "status": "measured",
                "index_summary": "no improvement found",
                "applies_to": {"dsl": ["triton"], "arch": ["gfx1100"]},
                "payload": {"mechanism": "flat-within-noise"},
            }
            conv_short = kit.convert_card_to_clean13(short_card)
            self.assertIsNotNone(conv_short)
            mech_out = conv_short["payload"]["established_fact"]["mechanism"]
            self.assertEqual(mech_out, "flat-within-noise")
            self.assertNotIn("verified on", mech_out)
            self.assertNotIn("architectural resource limits", mech_out)
            self.assertEqual(conv_short["evidence"]["raw"], {})
            self.assertNotEqual(conv_short["evidence"]["summary"]["confidence"], "measured")

            ev_card = dict(short_card)
            ev_card["provenance"] = {"measured_evidence": {"speedup_ratio": 0.99}}
            conv_ev = kit.convert_card_to_clean13(ev_card)
            self.assertEqual(conv_ev["evidence"]["raw"], {"speedup_ratio": 0.99})
            self.assertEqual(conv_ev["evidence"]["summary"]["confidence"], "measured")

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

    def test_maca_softfp8_card_isolation_and_c600_helpers(self) -> None:
        # New C600 anti-strategy card recalls on maca, stays isolated from gfx1100 and sm_80.
        maca_hits = kit.query_kb(REPO_ROOT / "kb", "raw fp8 lds consumer byte_perm dequant", arch="maca", stage="draft", limit=5)
        self.assertTrue(any("raw-lds-consumer-dequant-trap" in h["id"] for h in maca_hits), maca_hits)
        for foreign in ("gfx1100", "sm_80"):
            other_hits = kit.query_kb(REPO_ROOT / "kb", "raw fp8 lds consumer byte_perm dequant", arch=foreign, stage="draft", limit=5)
            self.assertFalse(any("raw-lds-consumer-dequant-trap" in h["id"] for h in other_hits), other_hits)

        # Gateway 429 classification: hard quota vs transient rate limit.
        hard = kit.classify_gateway_429("insufficient_quota: billing_hard_limit_reached", status=429, retry_after="60")
        self.assertTrue(hard["hard_quota"] and not hard["retryable"])
        soft = kit.classify_gateway_429("rate limit exceeded", status=429, retry_after="12")
        self.assertTrue(soft["is_429"] and soft["retryable"] and soft["retry_after_seconds"] == 12)

        # Malformed tool JSON detection + SEARCH/REPLACE text fallback + hotspot excerpt.
        self.assertTrue(kit.is_malformed_tool_json_error("invalid_function_arguments: not valid JSON"))
        self.assertFalse(kit.is_malformed_tool_json_error("HTTP 401 unauthorized invalid api key"))
        prop = kit.parse_text_edit_proposal(
            "CASE oproj-T1536\nMETHOD k64\nHYPOTHESIS widen K tile\n"
            "<<<<<<< SEARCH\nTILE_K = 32\n=======\nTILE_K = 64\n>>>>>>> REPLACE\n"
        )
        self.assertEqual(prop["method"], "k64")
        updated = kit.apply_search_replace_edits("x = 1\nTILE_K = 32\n", prop["edits"])
        self.assertIn("TILE_K = 64", updated)
        ex = kit.extract_hotspot_excerpts({"bring2": "a\nb\nwhile (K > 0) {\n  step();\n}\n"})
        self.assertIn("while (K > 0)", ex)

        # Root-anchor BF16 drift and gate-retest wakeup.
        self.assertTrue(kit.check_root_anchor_bf16_drift([0x3F80, 0x4000], [0x3F80, 0x4000])["passed"])
        self.assertFalse(kit.check_root_anchor_bf16_drift([0x3F80, 0x4000], [0x4000, 0x4080])["passed"])
        self.assertTrue(kit.is_eligible_for_gate_retest(
            {"status": "measured", "speedup": 1.006, "max_slowdown": 0.012, "case_slowdown_limit": 0.008},
            min_speedup=1.004,
            case_slowdown_limit=None,
        ))


if __name__ == "__main__":
    unittest.main()
