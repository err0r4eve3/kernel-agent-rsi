#!/usr/bin/env python3
"""Unit tests for karsi_official_adapter.py metadata extraction & parameter corner probes."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import karsi_official_adapter as adapter


class FakeMeta:
    def __init__(self, shared):
        self.shared = shared


class FakeCompiledKernel:
    def __init__(self, n_regs, n_spills, shared):
        self.n_regs = n_regs
        self.n_spills = n_spills
        self.metadata = FakeMeta(shared)


class TestOfficialAdapterM2(unittest.TestCase):
    def test_scratch_size_counts_as_spill(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "k.amdgcn"), "w") as f:
                f.write("; ScratchSize: 512\n")
            self.assertEqual(adapter.extract_triton_compile_metadata(None, td), {"n_spills": 512})

    def test_extract_triton_compile_metadata_from_live_and_disk(self):
        fake_jit = SimpleNamespace(
            device_caches={0: ({("fp16", 128): FakeCompiledKernel(96, 0, 16384)}, None)}
        )
        fake_mod = SimpleNamespace(my_kernel=fake_jit)
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "kern.json"), "w") as f:
                f.write('{"name": "k2", "num_warps": 8, "shared": 32768}')
            meta = adapter.extract_triton_compile_metadata(fake_mod, td)
        self.assertEqual(meta["n_regs"], 96)
        self.assertEqual(meta["n_spills"], 0)
        self.assertEqual(meta["shared_bytes"], 32768)

    def test_fast_native_signature_tracks_new_specializations_and_binary_tampering(self):
        rc = adapter.ResidentCaseCache()
        with tempfile.TemporaryDirectory() as td:
            # Empty cache falls back to source_sha256.
            self.assertEqual(adapter.fast_native_signature(td, "src-sha-1", rc.file_hashes), "src-sha-1")
            # Case 1 compiles small-bucket binary.
            hsaco1 = os.path.join(td, "small.hsaco")
            with open(hsaco1, "wb") as f:
                f.write(b"gfx1100-small-v1")
            sig_case1 = adapter.fast_native_signature(td, "src-sha-1", rc.file_hashes)
            self.assertNotEqual(sig_case1, "src-sha-1")
            # Case 30 compiles an additional large-bucket specialization binary under same cache_dir: signature MUST update!
            hsaco2 = os.path.join(td, "large.hsaco")
            with open(hsaco2, "wb") as f:
                f.write(b"gfx1100-large-v1")
            sig_case30 = adapter.fast_native_signature(td, "src-sha-1", rc.file_hashes)
            self.assertNotEqual(sig_case30, sig_case1)
            # Tampering with small.hsaco between preflight and timing MUST change signature immediately.
            with open(hsaco1, "wb") as f:
                f.write(b"gfx1100-small-TAMPERED-payload")
            sig_tampered = adapter.fast_native_signature(td, "src-sha-1", rc.file_hashes)
            self.assertNotEqual(sig_tampered, sig_case30)

    def test_resident_case_cache_per_case_metadata_and_mutation_eviction(self):
        rc = adapter.ResidentCaseCache()
        data_cache = {(1, 101): "io1", (2, 102): "io2"}
        replay_cache = {(1, 101 + 15485863): "rep1", (2, 102 + 15485863): "rep2"}
        rc.put_verified("shaA", 1, 101, "/tmp/o1.json", {"x": 1.0}, {"x": 2.0}, {"n_regs": 32})
        rc.put_verified("shaA", 2, 102, "/tmp/o2.json", {"x": 3.0}, {"x": 4.0}, {"n_regs": 64})
        self.assertEqual(rc.get_meta("shaA", 1)["n_regs"], 32)
        self.assertEqual(rc.get_meta("shaA", 2)["n_regs"], 64)
        self.assertIsNotNone(rc.get_verified("shaA", 1, 101))
        # Evicting case 1 on benchmark input mutation must wipe verified, data, and replay caches for case 1 only.
        rc.evict_on_mutation("shaA", 1, 101, data_cache, replay_cache, 15485863)
        self.assertIsNone(rc.get_verified("shaA", 1, 101))
        self.assertNotIn((1, 101), data_cache)
        self.assertNotIn((1, 101 + 15485863), replay_cache)
        self.assertIsNotNone(rc.get_verified("shaA", 2, 102))

    def test_moe_corner_check_catches_wrong_grouped_routing(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed locally")

        class RefMoE(nn.Module):
            def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0):
                super().__init__()
                self.top_k = top_k
                self.num_expert_groups = num_expert_groups
                self.topk_group = topk_group

            def forward(self, gating_output):
                scores = torch.softmax(gating_output.float(), dim=-1)
                if self.num_expert_groups > 0 and self.topk_group > 0:
                    n, ne = scores.shape
                    gs = ne // self.num_expert_groups
                    grouped = scores.view(n, self.num_expert_groups, gs)
                    _, top_g = torch.topk(grouped.amax(dim=-1), k=self.topk_group, dim=-1)
                    mask = torch.zeros(n, self.num_expert_groups, dtype=torch.bool, device=scores.device)
                    mask.scatter_(1, top_g, True)
                    scores = scores.masked_fill(~mask.unsqueeze(-1).expand(-1, -1, gs).reshape(n, ne), 0.0)
                w, ids = torch.topk(scores, k=self.top_k, dim=-1)
                return {"topk_weights": w, "topk_ids": ids.to(torch.int32)}

        class BrokenCandMoE(nn.Module):
            def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0):
                super().__init__()
                self.top_k = top_k

            def forward(self, gating_output):
                # Ignores num_expert_groups > 0!
                scores = torch.softmax(gating_output.float(), dim=-1)
                w, ids = torch.topk(scores, k=self.top_k, dim=-1)
                return {"topk_weights": w, "topk_ids": ids.to(torch.int32)}

        prob = {
            "problem_dir": "/tmp/moe_topk_gating_softmax",
            "ref_cls": RefMoE,
            "atol": 1e-4,
            "rtol": 1e-4,
        }
        ok_ref, err_ref = adapter.run_corner_checks(prob, SimpleNamespace(Model=RefMoE), device="cpu")
        self.assertTrue(ok_ref, err_ref)
        ok_bad, err_bad = adapter.run_corner_checks(prob, SimpleNamespace(Model=BrokenCandMoE), device="cpu")
        self.assertFalse(ok_bad)
        self.assertIn("corner_check[moe_topk_gating_softmax:", err_bad)

    def test_compare_tensors_and_raw_output_integrity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        want_fp32 = torch.linspace(-1.0, 1.0, 32, dtype=torch.float32)
        got_bf16 = want_fp32.to(torch.bfloat16)
        err_down = adapter.compare_tensors("out0", got_bf16, want_fp32, 1e-2, 1e-2)
        self.assertIsNotNone(err_down)
        self.assertIn("dtype_mismatch:", err_down)

        want_i32 = torch.tensor([1, 2, 3], dtype=torch.int32)
        got_f32 = torch.tensor([1.9, 2.0, 3.0], dtype=torch.float32)
        err_kind = adapter.compare_tensors("ids", got_f32, want_i32, 1e-2, 1e-2)
        self.assertIsNotNone(err_kind)
        self.assertIn("dtype_mismatch:", err_kind)

        x = torch.randn(8, 8)
        alias_err = adapter.check_raw_outputs_integrity((x[2:6],), {"x": x})
        self.assertIsNotNone(alias_err)
        self.assertIn("storage_overlap:", alias_err)
        # Reference-gated zero-copy slice (e.g. out[2] V pass-through in fused_qkv_rope):
        # permitted ONLY on indices where reference.py itself returns an input view.
        q_new, k_new = torch.randn(2, 4), torch.randn(2, 4)
        self.assertEqual(adapter.detect_overlapping_output_indices((q_new, k_new, x[4:8]), {"x": x}), {2})
        self.assertIsNone(adapter.check_raw_outputs_integrity((q_new, k_new, x[4:8]), {"x": x}, allowed_alias_indices={2}))
        self.assertIsNotNone(adapter.check_raw_outputs_integrity((x[0:4], k_new, x[4:8]), {"x": x}, allowed_alias_indices={2}))
        stride_err = adapter.check_raw_outputs_integrity((x.t(),), {}, [{"output_index": 0, "layout": "contiguous"}])
        self.assertIsNotNone(stride_err)
        self.assertIn("output_layout:", stride_err)

    def test_compare_output_list_diagnoses_sparse_near_tie_topk_flip_strictly(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        w_want = torch.full((64, 8), 0.125, dtype=torch.float32)
        w_got = w_want.clone()
        ids_want = torch.arange(512, dtype=torch.int32).reshape(64, 8)
        ids_got = ids_want.clone()
        # Flip a boundary expert (99 not in want top-k set) while weights match within tolerance: MUST fail strictly.
        ids_got[3, 7] = 99
        errs = adapter.compare_output_list("case6[A]", [ids_got, w_got], [ids_want, w_want], 1e-4, 1e-4)
        self.assertEqual(len(errs), 1)
        self.assertIn("1/512 integer elements mismatch", errs[0])
        self.assertIn("near-tie top-k index flip", errs[0])
        self.assertIn("raw pre-exp fp32 logits", errs[0])

        # Exact bit-identical reference-weight tie within the SAME top-k expert set (unstable GPU BitonicSort swap) passes.
        ids_tied = ids_want.clone()
        ids_tied[5, 2] = ids_want[5, 3]
        ids_tied[5, 3] = ids_want[5, 2]
        errs_tied = adapter.compare_output_list("case9[A]", [ids_tied, w_got], [ids_want, w_want], 1e-4, 1e-4)
        self.assertEqual(errs_tied, [])

        # Duplicate expert ID on a tied weight MUST still be rejected strictly.
        ids_dup = ids_want.clone()
        ids_dup[5, 3] = ids_want[5, 2]
        errs_dup = adapter.compare_output_list("case9[A]", [ids_dup, w_got], [ids_want, w_want], 1e-4, 1e-4)
        self.assertEqual(len(errs_dup), 1)

        # Swapping two experts inside top-k whose reference weights are NOT bit-identical MUST be rejected strictly.
        w_distinct = torch.linspace(0.30, 0.02, 8, dtype=torch.float32).unsqueeze(0).repeat(64, 1)
        errs_nontied = adapter.compare_output_list("case9[A]", [ids_tied, w_distinct], [ids_want, w_distinct], 1e-2, 1e-2)
        self.assertEqual(len(errs_nontied), 1)

        # Gross integer corruption (>2% mismatch) must NOT claim near-tie flip.
        ids_corrupt = torch.zeros_like(ids_want)
        errs_gross = adapter.compare_output_list("case6[A]", [ids_corrupt, w_got], [ids_want, w_want], 1e-4, 1e-4)
        self.assertEqual(len(errs_gross), 1)
        self.assertNotIn("near-tie top-k index flip", errs_gross[0])

    def test_signed_infinity_mask_parity_and_multi_output_oracle_sampling(self):
        try:
            import json
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        # 1. Exact -inf mask parity (e.g. topk_filter masked logits) must pass when both masks & finite values match.
        want = torch.full((4, 32), float("-inf"), dtype=torch.float32)
        want[:, :3] = torch.tensor([3.5, 2.0, 1.25], dtype=torch.float32)
        got_ok = want.clone()
        got_ok[:, :3] += 1e-5
        self.assertIsNone(adapter.compare_tensors("topk", got_ok, want, 1e-4, 1e-4))

        # 2. Masked threshold mismatch (got finite where want is -inf, or +inf instead of -inf) must fail strictly.
        got_bad_mask = want.clone()
        got_bad_mask[2, 3] = 1.24
        err_mask = adapter.compare_tensors("topk", got_bad_mask, want, 1e-4, 1e-4)
        self.assertIsNotNone(err_mask)
        self.assertIn("signed-infinity mask elements mismatch", err_mask)

        got_nan = want.clone()
        got_nan[0, 1] = float("nan")
        err_nan = adapter.compare_tensors("topk", got_nan, want, 1e-4, 1e-4)
        self.assertIsNotNone(err_nan)
        self.assertIn("NaN detected", err_nan)

        # 3. sample_oracle_outputs samples finite values across ALL outputs and emits strict RFC-8259 JSON.
        out_k_ref = torch.linspace(-1.0, 1.0, 128, dtype=torch.float32)
        out_q_ref = torch.linspace(2.0, 4.0, 512, dtype=torch.float32)
        e_ok, g_ok, inf_cnt = adapter.sample_oracle_outputs([want, out_k_ref, out_q_ref], [got_ok, out_k_ref, out_q_ref])
        self.assertEqual(inf_cnt, 0)
        self.assertGreater(len(e_ok), 128)
        # Ensure strict RFC-8259 JSON serialization (allow_nan=False throws if any NaN/Inf leaked).
        serialized = json.dumps({"expected": e_ok, "output": g_ok, "inf_mismatch_count": inf_cnt}, allow_nan=False)
        self.assertNotIn("Infinity", serialized)
        # Verify second/third output tensors (values >= 2.0 from out_q_ref) are actually represented!
        self.assertTrue(any(v >= 2.5 for v in e_ok))

        _, _, inf_cnt_bad = adapter.sample_oracle_outputs([want], [got_bad_mask])
        self.assertEqual(inf_cnt_bad, 1)

    def test_fp8_compare_tensors_and_normalized_oracle_config(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn not available")

        # 1. 1-ULP FP8 midpoint flip (416 vs 448) must pass, while 2-ULP (384 vs 448) and wrong dialect must fail.
        want_f32 = torch.linspace(-400.0, 400.0, 64, dtype=torch.float32)
        want_f32[0] = 448.0
        want_fp8 = want_f32.to(torch.float8_e4m3fn)
        got_1ulp_f32 = want_fp8.to(torch.float32)
        got_1ulp_f32[0] = 416.0  # exact 1 FP8 E4M3FN ULP below 448.0
        got_1ulp = got_1ulp_f32.to(torch.float8_e4m3fn)
        self.assertIsNone(adapter.compare_tensors("q_fp8", got_1ulp, want_fp8, 1e-2, 1e-2))

        got_2ulp_f32 = want_fp8.to(torch.float32)
        got_2ulp_f32[0] = 384.0  # 2 ULPs below 448.0 (diff=64 > 32 + 4.49)
        got_2ulp = got_2ulp_f32.to(torch.float8_e4m3fn)
        err_2ulp = adapter.compare_tensors("q_fp8", got_2ulp, want_fp8, 1e-2, 1e-2)
        self.assertIsNotNone(err_2ulp)

        if hasattr(torch, "float8_e4m3fnuz"):
            got_wrong_dialect = torch.zeros_like(want_f32).to(torch.float8_e4m3fnuz)
            err_dialect = adapter.compare_tensors("q_fp8", got_wrong_dialect, want_fp8, 1e-2, 1e-2)
            self.assertIsNotNone(err_dialect)
            self.assertIn("FP8 dialect mismatch", err_dialect)

        # 2. oracle_config_for_outputs tags ulp_dtype=fp8_e4m3fn and normalizes [-448, 448] into [-1, 1].
        scales = torch.full((4,), 0.002, dtype=torch.float32)
        cfg = adapter.oracle_config_for_outputs([want_fp8, scales])
        self.assertEqual(cfg.get("ulp_dtype"), "fp8_e4m3fn")
        e_s, g_s, _ = adapter.sample_oracle_outputs([want_fp8, scales], [got_1ulp, scales])
        self.assertLessEqual(max(abs(v) for v in e_s), 1.0001)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(e_s, g_s)), 32.0 / 448.0 + 1e-5)

        # 3. Unclamped E4M3 overflow cliff: NaN <-> 448.0 passes, whereas interior NaN (e.g. want=12.0, got=NaN) fails closed.
        ov_want_f32 = want_f32.clone()
        ov_want_f32[1] = float("nan")
        ov_want_fp8 = ov_want_f32.to(torch.float8_e4m3fn)
        ov_got_f32 = ov_want_fp8.to(torch.float32)
        ov_got_f32[1] = 448.0
        ov_got_fp8 = ov_got_f32.to(torch.float8_e4m3fn)
        self.assertIsNone(adapter.compare_tensors("ov_ok", ov_got_fp8, ov_want_fp8, 1e-2, 1e-2))

        bad_nan_f32 = want_fp8.to(torch.float32)
        bad_nan_f32[10] = float("nan")  # interior value (~-273 -> NaN, |want|<416) must fail!
        bad_nan_fp8 = bad_nan_f32.to(torch.float8_e4m3fn)
        self.assertIsNotNone(adapter.compare_tensors("ov_bad", bad_nan_fp8, want_fp8, 1e-2, 1e-2))

        # 4. Fused (fp8, fp32_scale, bf16_residual) tuple allows 1-BF16-ULP midpoint shift on fp32 scale
        # (e.g. 7.1875/240 vs 7.21875/240 = 0.0001302) while rejecting >1% drift and keeping non-FP8 fp32 strict.
        res_bf16 = torch.ones((4, 8), dtype=torch.bfloat16)
        w_scale = torch.tensor([[7.1875 / 240.0], [5.46875 / 240.0], [3.0 / 240.0], [6.0 / 240.0]], dtype=torch.float32)
        g_scale_1ulp = torch.tensor([[7.21875 / 240.0], [5.50000 / 240.0], [3.0 / 240.0], [6.0 / 240.0]], dtype=torch.float32)
        self.assertEqual(
            adapter.compare_output_list("rmsq", [got_1ulp, g_scale_1ulp, res_bf16], [want_fp8, w_scale, res_bf16], 1e-2, 1e-2),
            [],
        )
        # Without an FP8 sibling (e.g. gated_delta_rule_update returning (bf16_out, fp32_state)), fp32 stays locked at 1e-4!
        self.assertNotEqual(
            adapter.compare_output_list("gdn", [res_bf16, g_scale_1ulp], [res_bf16, w_scale], 1e-2, 1e-2),
            [],
        )
        # Wrong scale divisor (e.g. /448 instead of /240) in (fp8, fp32, bf16) still fails closed.
        self.assertNotEqual(
            adapter.compare_output_list("rmsq_bad", [got_1ulp, w_scale * (240.0 / 448.0), res_bf16], [want_fp8, w_scale, res_bf16], 1e-2, 1e-2),
            [],
        )

    def test_chunked_4d_compare_tensors_and_large_oracle_sampling(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        # Exceed 16M-element chunk boundary on a 4D tensor (18M elements) so chunking, cross-chunk
        # first_bad_idx, cross-chunk max_abs_err, and >4M oracle strided sampling are all exercised.
        n_total = 18 * 1024 * 1024
        want_4d = torch.ones((18, 64, 128, 128), dtype=torch.float32)
        got_4d = want_4d.clone()
        self.assertIsNone(adapter.compare_tensors("state", got_4d, want_4d, 1e-4, 1e-4))

        # Inject first mismatch in chunk 0 and larger mismatch in chunk 1; verify exact flat idx and max_abs_err.
        flat_g = got_4d.reshape(-1)
        flat_g[100] = 1.005
        flat_g[n_total - 7] = 1.25
        err_chunk = adapter.compare_tensors("state", got_4d, want_4d, 1e-4, 1e-4)
        self.assertIsNotNone(err_chunk)
        self.assertIn(f"2/{n_total} elements outside", err_chunk)
        self.assertIn("first bad flat idx 100:", err_chunk)
        self.assertIn("max_abs_err=0.25", err_chunk)

        # Verify >4M sample_oracle_outputs still catches interior NaN/Inf in chunk 1 while returning bounded samples.
        flat_g[100] = 1.0
        flat_g[n_total - 7] = float("inf")
        e_s, g_s, inf_bad = adapter.sample_oracle_outputs([want_4d], [got_4d])
        self.assertEqual(inf_bad, 1)
        self.assertGreater(len(e_s), 64)

    def test_load_or_cache_replay_outputs_reuses_disk_and_invalidates_on_problem_edit(self):
        import contextlib
        import pickle
        import sys
        from unittest import mock

        ctx = contextlib.nullcontext()
        equal_fn = lambda a, b: a == b
        mk_val = lambda: [[1.0, 2.0, 3.0]]
        try:
            import torch

            equal_fn = lambda a, b: bool(torch.equal(a[0], b[0]))
            mk_val = lambda: [torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)]
        except ImportError:
            from pathlib import Path

            fake_torch = SimpleNamespace(
                save=lambda obj, path: Path(path).write_bytes(pickle.dumps(obj)),
                load=lambda path, map_location=None: pickle.loads(Path(path).read_bytes()),
            )
            ctx = mock.patch.dict(sys.modules, {"torch": fake_torch})

        with ctx, tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "op_rmsnorm")
            croot = os.path.join(td, "cache")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "reference.py"), "w") as f:
                f.write("scale = 1.0\n")
            with open(os.path.join(pdir, "shapes.json"), "w") as f:
                f.write('{"1": {"n": 16}}\n')

            calls = {"n": 0}

            def compute_v1():
                calls["n"] += 1
                return mk_val()

            out1, hit1 = adapter.load_or_cache_replay_outputs(pdir, 1, 15485964, compute_v1, cache_root=croot, profile_suffix="")
            self.assertFalse(hit1)
            self.assertEqual(calls["n"], 1)

            out2, hit2 = adapter.load_or_cache_replay_outputs(pdir, 1, 15485964, compute_v1, cache_root=croot, profile_suffix="")
            self.assertTrue(hit2)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(equal_fn(out1, out2))

            # Modifying reference.py must invalidate the content-addressed cache directory.
            with open(os.path.join(pdir, "reference.py"), "w") as f:
                f.write("scale = 2.0\n")
            out3, hit3 = adapter.load_or_cache_replay_outputs(pdir, 1, 15485964, compute_v1, cache_root=croot, profile_suffix="")
            self.assertFalse(hit3)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(len(out3), 1)

            # The skew profile changes the inputs, so it never shares a file with standard or another alpha.
            for alpha in (1.301, 1.302):
                suffix = adapter.profile_ref_suffix("skew", alpha)
                _, hit = adapter.load_or_cache_replay_outputs(pdir, 1, 15485964, compute_v1, cache_root=croot, profile_suffix=suffix)
                self.assertFalse(hit)

    def test_reference_cache_dir_follows_harness_and_query_b_offset(self):
        import shutil
        import sys
        from unittest import mock

        rules = sys.modules["karsi_py_eval"]
        with tempfile.TemporaryDirectory() as td:
            here = os.path.join(td, "adapter.py")
            shared = os.path.join(td, "karsi_py_eval.py")
            shutil.copy(adapter.__file__, here)
            shutil.copy(rules.__file__, shared)
            with mock.patch.object(adapter, "__file__", here), mock.patch.object(rules, "__file__", shared):
                seen = [adapter.problem_ref_cache_dir(td)]
                self.assertEqual(seen[0], adapter.problem_ref_cache_dir(td))
                for path in (here, shared):
                    with open(path, "a") as f:
                        f.write("# edited\n")
                    seen.append(adapter.problem_ref_cache_dir(td))
                with mock.patch.dict(os.environ, {"KARSI_QUERY_B_SEED_OFFSET": "11"}):
                    seen.append(adapter.problem_ref_cache_dir(td))
        self.assertEqual(len(set(seen)), 4)

    def test_isolated_bench_commands_flush_only_when_cold(self):
        import contextlib
        import io
        import json
        import sys
        from unittest import mock

        torch = mock.MagicMock()
        torch.is_tensor.return_value = False
        torch.cuda.Event.elapsed_time.return_value = 0.001
        dirty_zero = torch.empty.return_value.zero_
        problem = SimpleNamespace(Model=mock.MagicMock(), _make_inputs=lambda **_kw: {})
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"torch": torch, "triton": None}), \
                mock.patch.dict(os.environ, {"KARSI_OFF_REF_CACHE_DIR": os.path.join(td, "refs")}), \
                mock.patch.object(adapter, "_load_py", return_value=problem), \
                mock.patch.object(adapter, "make_runner", return_value=lambda **_kw: ()), \
                mock.patch.object(adapter, "run_corner_checks", return_value=(True, "")), \
                mock.patch.object(adapter, "extract_triton_compile_metadata", return_value={}), \
                mock.patch.object(adapter, "preload_gpu_steady") as preload_mock, \
                mock.patch.object(adapter, "load_or_cache_replay_outputs", return_value=([], True)):
            for name, body in (("shapes.json", {"1": {}}), ("metadata.json", {}), ("cand.py", {})):
                with open(os.path.join(td, name), "w") as f:
                    json.dump(body, f)
            for action in ("bench", "bench-multi"):
                for mode, want in ((["--timing-mode", "warm"], 0), (["--timing-mode", "cold"], 3), ([], 3)):
                    with self.subTest(action=action, mode=mode):
                        dirty_zero.reset_mock()
                        torch.sum.reset_mock()
                        torch.cuda._sleep.reset_mock()
                        preload_mock.reset_mock()
                        out = io.StringIO()
                        with contextlib.redirect_stdout(out):
                            adapter.main([action, "--problem-dir", td, "--source", os.path.join(td, "cand.py"),
                                          "--case", "1", "--cases", "1", "--samples", "3", "--flush-bytes", "4096", *mode])
                        doc = json.loads(out.getvalue())
                        doc = doc["cases"]["1"] if action == "bench-multi" else doc
                        self.assertEqual(doc["pre_call_flushes"], want)
                        self.assertEqual(dirty_zero.call_count, 0)
                        self.assertEqual(torch.sum.call_count, 2 * want)
                        self.assertEqual(preload_mock.call_count, 1)
                        self.assertEqual(torch.cuda._sleep.call_count, 3 if want == 0 else 0)
                        self.assertIn("gpu_event_us", doc)
                        self.assertIn("wall_us", doc)

    def test_high_dynamic_range_bf16_softcap_oracle_power_of_two_normalization(self):
        self.assertEqual(adapter.power_of_two_fullscale_divisor(0.95, "torch.bfloat16"), 1.0)
        self.assertEqual(adapter.power_of_two_fullscale_divisor(13.5, "torch.bfloat16"), 16.0)
        self.assertEqual(adapter.power_of_two_fullscale_divisor(29.8, "torch.bfloat16"), 32.0)
        self.assertEqual(adapter.power_of_two_fullscale_divisor(512.0, "torch.int32"), 1.0)

        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")

        # Reproduce DiT AdaLN softcap=30 * gate output range [8.0, 15.5], where 1 BF16 ULP == 0.0625.
        ref_bf16 = torch.linspace(8.0, 15.5, 1024, dtype=torch.bfloat16)
        cand_1ulp = ref_bf16.clone()
        cand_1ulp[-1] = torch.tensor(float(ref_bf16[-1]) + 0.0625, dtype=torch.bfloat16)
        e_s, g_s, inf_bad = adapter.sample_oracle_outputs([ref_bf16], [cand_1ulp])
        self.assertEqual(inf_bad, 0)
        max_norm_err = max(abs(a - b) for a, b in zip(e_s, g_s) if b is not None)
        # Divided by 2^4 = 16.0: 0.0625 / 16.0 == 0.00390625 << 0.05 max_atol.
        self.assertLessEqual(max_norm_err, 0.004)

        # Genuine large error (1.25 on 15.5 -> 1.25 / 16.0 = 0.078125 > 0.06 max_atol) MUST remain catchable.
        cand_bad = ref_bf16.clone()
        cand_bad[-1] = torch.tensor(float(ref_bf16[-1]) - 1.25, dtype=torch.bfloat16)
        e_b, g_b, _ = adapter.sample_oracle_outputs([ref_bf16], [cand_bad])
        max_bad_err = max(abs(a - b) for a, b in zip(e_b, g_b) if b is not None)
        self.assertGreater(max_bad_err, 0.06)

    def test_profile_subkernel_hotspot_and_lowered_ir_export_hooks(self):
        import tempfile

        self.assertTrue(callable(adapter.capture_torch_subkernel_hotspots))
        self.assertTrue(callable(adapter.export_lowered_ir_artifacts))
        with tempfile.TemporaryDirectory() as triton_dir, tempfile.TemporaryDirectory() as out_dir:
            asm = os.path.join(triton_dir, "_decode_stage1.amdgcn")
            with open(asm, "w") as f:
                f.write("; amdgcn\ns_endpgm\n")
            exported = adapter.export_lowered_ir_artifacts([triton_dir], out_dir)
            self.assertEqual(len(exported), 1)
            self.assertEqual(os.path.basename(exported[0]), "_decode_stage1.amdgcn")

    def test_graph_capture_flag_and_skew_helpers_wired(self):
        parsed = adapter.parse_args([
            "check-multi",
            "--problem-dir", "/tmp/moe_align_block_size",
            "--check-graph-capture",
            "--workload-profile", "skew",
            "--zipf-alpha", "1.35",
        ])
        self.assertTrue(parsed.check_graph_capture)
        self.assertEqual(parsed.workload_profile, "skew")
        self.assertAlmostEqual(parsed.zipf_alpha, 1.35)
        self.assertTrue(callable(adapter.check_graph_capture))
        rows = adapter.build_zipfian_topk_ids(128, 64, 4, alpha=1.35, seed=2026)
        stats = adapter.summarize_routing_skew(rows, 64)
        self.assertGreaterEqual(stats["empty_experts"], 16)
        self.assertGreater(stats["imbalance_ratio"], 2.5)

    def test_resident_replay_never_uses_sampled_checksum_shortcut(self):
        import contextlib
        import io
        import json
        import sys
        from unittest import mock

        rc = adapter.ResidentCaseCache()
        self.assertFalse(hasattr(rc, "verified_replays"))
        src_path = os.path.join(os.path.dirname(__file__), "karsi_official_adapter.py")
        with open(src_path, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("replay_fast_sig", src)
        self.assertNotIn("record_replay_sig", src)
        self.assertNotIn("verified_replays", src)

        # Behavioral check (N68): a second resident request for the same (source, case, seed)
        # hits the cached preflight fast path, yet MUST still run real post-bench replay and
        # reject a candidate whose replay output diverges on the repeated call.
        class _FakeTensor:
            def __init__(self, vals):
                self.vals = list(vals)
                self.shape = (len(self.vals),)
                self.dtype = "torch.float32"

            def numel(self):
                return len(self.vals)

            def element_size(self):
                return 4

            def stride(self):
                return (1,)

            def is_contiguous(self):
                return True

            def is_floating_point(self):
                return True

            def flatten(self):
                return self

            def float(self):
                return self

            def sum(self):
                return sum(self.vals)

            def detach(self):
                return self

            def cpu(self):
                return self

            def clone(self):
                return _FakeTensor(self.vals)

            def to(self, *a, **kw):
                return self

            def untyped_storage(self):
                return SimpleNamespace(data_ptr=lambda: id(self), nbytes=lambda: self.numel() * 4)

            def __getitem__(self, item):
                return _FakeTensor(self.vals[item]) if isinstance(item, slice) else self.vals[item]

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.Event.elapsed_time.return_value = 0.001
        fake_torch.is_tensor.side_effect = lambda o: isinstance(o, _FakeTensor)
        fake_torch.float32 = "torch.float32"

        class _FakeRefModel:
            def __init__(self, **_kw):
                pass

            def eval(self):
                return self

            def __call__(self, x):
                return _FakeTensor([v * 2.0 for v in x.vals])

        replay_calls = {"n": 0}

        class _DivergeOnSecondReplayCand:
            def __init__(self, **_kw):
                pass

            def eval(self):
                return self

            def __call__(self, x):
                # Distinguish replay input (vals[0] == 7.0) from normal input (vals[0] == 1.0).
                if x.vals and x.vals[0] == 7.0:
                    replay_calls["n"] += 1
                    if replay_calls["n"] >= 2:
                        return _FakeTensor([v * 2.0 + 5.0 for v in x.vals])
                return _FakeTensor([v * 2.0 for v in x.vals])

        seed_calls = {"n": 0}

        def _fake_make_inputs(**_kw):
            seed_calls["n"] += 1
            # First two draws are A/B for preflight; subsequent draw is warm/replay.
            return {"x": _FakeTensor([7.0, 8.0, 9.0, 10.0]) if seed_calls["n"] >= 4 else _FakeTensor([1.0, 2.0, 3.0, 4.0])}

        compared_labels = []

        def _real_compare(label, got_list, want_list, atol, rtol):
            compared_labels.append(label)
            errs = []
            for idx, (g, w) in enumerate(zip(got_list, want_list)):
                diff = max(abs(a - b) for a, b in zip(g.vals, w.vals))
                if diff > atol:
                    errs.append(f"{label}[{idx}]: max_diff={diff}")
            return errs

        with tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "op_replay_probe")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "shapes.json"), "w") as f:
                json.dump({"1": {"init_kwargs": {}, "input_kwargs": {}}}, f)
            with open(os.path.join(pdir, "metadata.json"), "w") as f:
                json.dump({"dtype": "float32"}, f)
            cand_src = os.path.join(td, "cand.py")
            with open(cand_src, "w") as f:
                f.write("def run(): return 1\n")

            problem = SimpleNamespace(Model=_FakeRefModel, _make_inputs=_fake_make_inputs)
            reqs = [
                {"id": 1, "case": 1, "seed": 100, "samples": 2, "source_path": cand_src, "workload_profile": "standard"},
                {"id": 2, "case": 1, "seed": 100, "samples": 2, "source_path": cand_src, "workload_profile": "standard"},
            ]
            stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in reqs))
            stdout = io.StringIO()

            def _fake_load_py(path, mod_name):
                if mod_name in ("karsi_off_ref", "karsi_off_inp"):
                    return problem
                return SimpleNamespace(Model=_DivergeOnSecondReplayCand)

            with mock.patch.dict(sys.modules, {"torch": fake_torch, "triton": None}), \
                    mock.patch.dict(os.environ, {"KARSI_OFF_REF_CACHE_DIR": os.path.join(td, "refs")}), \
                    mock.patch.object(adapter, "_load_py", side_effect=_fake_load_py), \
                    mock.patch.object(adapter, "run_corner_checks", return_value=(True, "")), \
                    mock.patch.object(adapter, "compare_output_list", side_effect=_real_compare), \
                    mock.patch.object(adapter, "sample_oracle_outputs", return_value=([1.0], [1.0], 0)), \
                    mock.patch.object(adapter, "check_raw_outputs_integrity", return_value=None), \
                    mock.patch.object(adapter, "detect_overlapping_output_indices", return_value=set()), \
                    mock.patch.object(adapter, "extract_triton_compile_metadata", return_value={}), \
                    mock.patch.object(adapter, "preload_gpu_steady"), \
                    mock.patch.object(adapter, "load_or_cache_replay_outputs", return_value=([_FakeTensor([14.0, 16.0, 18.0, 20.0])], True)), \
                    mock.patch.object(fake_torch, "save", side_effect=lambda obj, p: __import__("pathlib").Path(p).write_text("{}")), \
                    mock.patch.object(sys, "stdin", stdin), \
                    contextlib.redirect_stdout(stdout):
                adapter.main(["resident", "--problem-dir", pdir])

            replies = [json.loads(line) for line in stdout.getvalue().splitlines() if line.startswith("{")]
            self.assertEqual(len(replies), 2)
            self.assertTrue(replies[0]["result"]["correct"], replies[0])
            self.assertEqual(compared_labels.count("case1[replay]"), 2, f"replay must execute on both requests, got {compared_labels}")
            self.assertFalse(replies[1]["result"]["correct"], f"second request must reject divergent replay: {replies[1]}")
            self.assertEqual(replies[1]["result"].get("error_stage"), "post_bench_replay", replies[1])
            self.assertIn("case1[replay]", replies[1]["result"].get("check_stderr", ""))

    def test_n62_evict_on_mutation_handles_skew_tuple_and_data_bytes(self):
        rc = adapter.ResidentCaseCache()
        data_cache = {
            (1, 101): ("std_io", 4096),
            (1, 101, "skew", 1.3): ("skew_io", 8192),
            (2, 102): ("other_io", 2048),
        }
        data_bytes = [4096 + 8192 + 2048]
        replay_cache = {
            (1, 101 + 15485863): "rep_std",
            (1, 101 + 15485863, "skew", 1.3): "rep_skew",
        }
        rc.evict_on_mutation(
            "shaA", 1, 101, data_cache, replay_cache, 15485863,
            data_key=(1, 101, "skew", 1.3), data_bytes=data_bytes,
        )
        self.assertNotIn((1, 101, "skew", 1.3), data_cache)
        self.assertIn((1, 101), data_cache)
        self.assertEqual(data_bytes[0], 4096 + 2048)
        self.assertEqual(replay_cache, {})

    def test_n62_n63_resident_preflight_mutation_evicts_and_oracle_paths_isolate_profiles(self):
        import contextlib
        import io
        import json
        import sys
        from unittest import mock

        class _FakeTensor:
            def __init__(self, vals, shape=None, dtype="torch.float32"):
                self.vals = list(vals)
                self.shape = tuple(shape or (len(self.vals),))
                self.dtype = dtype

            def numel(self):
                n = 1
                for d in self.shape:
                    n *= d
                return n

            def element_size(self):
                return 4

            def flatten(self):
                return self

            def float(self):
                return self

            def sum(self):
                return sum(self.vals)

            def __getitem__(self, item):
                if isinstance(item, slice):
                    return _FakeTensor(self.vals[item])
                return self.vals[item]

            def detach(self):
                return self

            def cpu(self):
                return self

            def clone(self):
                return _FakeTensor(self.vals, self.shape, self.dtype)

            def is_floating_point(self):
                return True

            def is_contiguous(self):
                return True

            def untyped_storage(self):
                return SimpleNamespace(data_ptr=lambda: id(self), nbytes=lambda: self.numel() * 4)

            def stride(self):
                return (1,)

            def to(self, *a, **kw):
                return self

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.Event.elapsed_time.return_value = 0.001
        fake_torch.is_tensor.side_effect = lambda o: isinstance(o, _FakeTensor)
        fake_torch.float32 = "torch.float32"

        class _FakeRefModel:
            def __init__(self, **_kw):
                pass

            def eval(self):
                return self

            def __call__(self, x):
                return _FakeTensor([v * 2.0 for v in x.vals], x.shape)

        def _fake_make_inputs(**_kw):
            return {"x": _FakeTensor([1.0, 2.0, 3.0, 4.0])}

        # Candidate 1 mutates input on first call; Candidate 2 is clean and sees rebuilt inputs.
        cand_calls = {"n": 0}
        def _mutating_cand(x):
            cand_calls["n"] += 1
            x.vals[0] = 999.0  # poison cached input in-place!
            return _FakeTensor([v * 2.0 for v in x.vals], x.shape)

        def _clean_cand(x):
            return _FakeTensor([v * 2.0 for v in x.vals], x.shape)

        class _FakeCandModel:
            def __init__(self, fn):
                self._fn = fn

            def eval(self):
                return self

            def __call__(self, x):
                return self._fn(x)

        class _MutatingCandModel(_FakeCandModel):
            def __init__(self, **_kw):
                super().__init__(_mutating_cand)

        class _CleanCandModel(_FakeCandModel):
            def __init__(self, **_kw):
                super().__init__(_clean_cand)

        with tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "op_probe")
            os.makedirs(pdir, exist_ok=True)
            for fname, body in (
                ("shapes.json", {"1": {"init_kwargs": {}, "input_kwargs": {}}}),
                ("metadata.json", {"dtype": "float32"}),
            ):
                with open(os.path.join(pdir, fname), "w") as f:
                    json.dump(body, f)
            bad_src = os.path.join(td, "bad.py")
            good_src = os.path.join(td, "good.py")
            with open(bad_src, "w") as f:
                f.write("def run(): pass\n")
            with open(good_src, "w") as f:
                f.write("def run(): return 1\n")

            problem = SimpleNamespace(Model=_FakeRefModel, _make_inputs=_fake_make_inputs)
            reqs = [
                {"id": 1, "case": 1, "seed": 100, "samples": 2, "source_path": bad_src, "workload_profile": "skew", "zipf_alpha": 1.3},
                {"id": 2, "case": 1, "seed": 100, "samples": 2, "source_path": good_src, "workload_profile": "skew", "zipf_alpha": 1.3},
                {"id": 3, "case": 1, "seed": 100, "samples": 2, "source_path": good_src, "workload_profile": "standard"},
                {"id": 4, "case": 1, "seed": 100, "samples": 2, "source_path": good_src, "workload_profile": "standard"},
            ]
            stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in reqs))
            stdout = io.StringIO()

            def _fake_load_py(path, mod_name):
                if mod_name == "karsi_off_ref" or mod_name == "karsi_off_inp":
                    return problem
                return SimpleNamespace(Model=_MutatingCandModel if path == bad_src else _CleanCandModel)

            with mock.patch.dict(sys.modules, {"torch": fake_torch, "triton": None}), \
                    mock.patch.dict(os.environ, {"KARSI_OFF_REF_CACHE_DIR": os.path.join(td, "refs")}), \
                    mock.patch.object(adapter, "_load_py", side_effect=_fake_load_py), \
                    mock.patch.object(adapter, "run_corner_checks", return_value=(True, "")), \
                    mock.patch.object(adapter, "compare_output_list", return_value=[]), \
                    mock.patch.object(adapter, "sample_oracle_outputs", return_value=([1.0], [1.0], 0)), \
                    mock.patch.object(adapter, "check_raw_outputs_integrity", return_value=None), \
                    mock.patch.object(adapter, "detect_overlapping_output_indices", return_value=set()), \
                    mock.patch.object(adapter, "extract_triton_compile_metadata", return_value={}), \
                    mock.patch.object(adapter, "preload_gpu_steady"), \
                    mock.patch.object(adapter, "load_or_cache_replay_outputs", return_value=([_FakeTensor([2.0, 4.0, 6.0, 8.0])], True)), \
                    mock.patch.object(fake_torch, "save", side_effect=lambda obj, p: __import__("pathlib").Path(p).write_text("{}")), \
                    mock.patch.object(sys, "stdin", stdin), \
                    contextlib.redirect_stdout(stdout):
                adapter.main(["resident", "--problem-dir", pdir])

            replies = [json.loads(line) for line in stdout.getvalue().splitlines() if line.startswith("{")]
            self.assertEqual(len(replies), 4)
            # N62: req 1 mutated input -> failed AND evicted poisoned skew entry so req 2 rebuilt clean input and passed!
            self.assertFalse(replies[0]["result"]["correct"])
            self.assertIn("mutated read-only input", replies[0]["result"]["check_stderr"])
            self.assertTrue(replies[1]["result"]["correct"], replies[1])
            self.assertTrue(replies[2]["result"]["correct"], replies[2])
            self.assertTrue(replies[3]["result"]["correct"], replies[3])
            # N63: skew oracle path and standard oracle path must be distinct and include problem tag.
            oracle_skew = replies[1]["result"]["oracle_out_path"]
            oracle_std = replies[3]["result"]["oracle_out_path"]
            self.assertNotEqual(oracle_skew, oracle_std)
            self.assertIn("_skew_a1p3", oracle_skew)
            self.assertNotIn("_skew_", oracle_std)
            self.assertIn("op_probe_", os.path.basename(oracle_std))

    def test_n65_paged_attention_decode_skew_caps_rows_and_fills_valid_pages(self):
        import contextlib
        import io
        import json
        import sys
        from unittest import mock

        class _FakePagedTensor:
            def __init__(self, data, dtype="int32"):
                self.data = data
                self.dtype = dtype
                if isinstance(data, list) and data and isinstance(data[0], list):
                    self.shape = (len(data), len(data[0]))
                    self.ndim = 2
                elif isinstance(data, list):
                    self.shape = (len(data),)
                    self.ndim = 1
                else:
                    self.shape = ()
                    self.ndim = 0
                self.device = "cpu"

            def numel(self):
                n = 1
                for d in self.shape:
                    n *= d
                return n

            def stride(self):
                return (self.shape[1], 1) if self.ndim == 2 else (1,)

            def is_contiguous(self):
                return True

            def sum(self):
                flat = [x for row in self.data for x in row] if self.ndim == 2 else self.data
                return SimpleNamespace(item=lambda: sum(flat))

            def max(self):
                flat = [x for row in self.data for x in row] if self.ndim == 2 else self.data
                return SimpleNamespace(item=lambda: max(flat))

            def clone(self):
                copied = [list(r) for r in self.data] if self.ndim == 2 else list(self.data)
                return _FakePagedTensor(copied, self.dtype)

            def tolist(self):
                return [list(r) for r in self.data] if self.ndim == 2 else list(self.data)

            def __getitem__(self, idx):
                if isinstance(idx, int):
                    return _FakePagedTensor(self.data[idx], self.dtype)
                r, c = idx
                return self.data[r][c]

            def __setitem__(self, idx, val):
                r, c = idx
                self.data[r][c] = val

        class _FakeCache:
            def __init__(self, shape):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = "bfloat16"

            def numel(self):
                n = 1
                for d in self.shape:
                    n *= d
                return n

            def stride(self):
                s = [1] * self.ndim
                for i in range(self.ndim - 2, -1, -1):
                    s[i] = s[i + 1] * self.shape[i + 1]
                return tuple(s)

            def is_contiguous(self):
                return True

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.is_tensor.side_effect = lambda o: isinstance(o, (_FakePagedTensor, _FakeCache))
        fake_torch.tensor.side_effect = lambda data, dtype=None, device=None: _FakePagedTensor(list(data), dtype=dtype)

        # 4 seqs, each initially seq_len=32 (budget=128). block_tables has 4 cols * block_size=16 => row_cap=64.
        # Uncapped extreme skew (75% of 128 = 96) would exceed row_cap=64!
        # Also block_tables has -1 padding beyond the initial 2 blocks.
        def _mk_inputs(**_kw):
            return {
                "seq_lens": _FakePagedTensor([32, 32, 32, 32]),
                "block_tables": _FakePagedTensor([
                    [0, 1, -1, -1],
                    [2, 3, -1, -1],
                    [4, 5, -1, -1],
                    [6, 7, -1, -1],
                ]),
                "v_cache": _FakeCache((16, 2, 128, 16)),
                "k_cache": _FakeCache((16, 2, 16, 16, 8)),
            }

        captured = {}
        def _fake_model(**_kw):
            return SimpleNamespace(eval=lambda: (lambda **_k: ()))

        with tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "paged_attention_decode")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "shapes.json"), "w") as f:
                json.dump({"1": {"init_kwargs": {}, "input_kwargs": {}}}, f)
            with open(os.path.join(pdir, "metadata.json"), "w") as f:
                json.dump({"dtype": "bfloat16"}, f)
            problem = SimpleNamespace(Model=_fake_model, _make_inputs=_mk_inputs)

            def _capture_inspect(prob_obj):
                captured["sl"] = None
                return None

            with mock.patch.dict(sys.modules, {"torch": fake_torch, "triton": None}), \
                    mock.patch.object(adapter, "_load_py", return_value=problem):
                out = io.StringIO()
                # Run cmd_inspect which invokes build_single_input -> _apply_official_skew_override
                # We intercept _FakePagedTensor creation via fake_torch.tensor / inputs returned by _mk_inputs.
                seen_inputs = []
                def _wrapped_mk(**kw):
                    d = _mk_inputs(**kw)
                    seen_inputs.append(d)
                    return d
                problem._make_inputs = _wrapped_mk
                with contextlib.redirect_stdout(out):
                    adapter.main(["inspect", "--problem-dir", pdir, "--case", "1", "--workload-profile", "skew"])
                skewed = seen_inputs[0]
                lens = skewed["seq_lens"].tolist()
                bt = skewed["block_tables"].tolist()
                self.assertEqual(sum(lens), 128)
                self.assertTrue(all(0 <= x <= 64 for x in lens), f"row exceeded max_blks*block_size=64: {lens}")
                self.assertIn(0, lens)
                for r, slen in enumerate(lens):
                    need_b = (slen + 15) // 16 if slen > 0 else 0
                    self.assertTrue(all(0 <= bt[r][c] < 16 for c in range(need_b)), f"row {r} invalid pages: {bt[r]} for len {slen}")
                    self.assertEqual(len(set(bt[r][:need_b])), need_b, f"row {r} duplicate pages: {bt[r][:need_b]}")


class FakeTensor:
    """The part of a tensor that the two judges touch, so that both run without PyTorch."""

    dtype = "torch.float32"

    def __init__(self, vals):
        self.vals = list(vals)
        self.shape = (len(self.vals),)

    def numel(self):
        return len(self.vals)

    def element_size(self):
        return 4

    def flatten(self):
        return self

    float = detach = cpu = flatten

    def sum(self):
        return sum(self.vals)

    def clone(self):
        return FakeTensor(self.vals)

    def __getitem__(self, item):
        return FakeTensor(self.vals[item])


def doubles(x):
    return FakeTensor([v * 2.0 for v in x.vals])


def writes_its_input(x):
    x.vals[0] = 9.0
    return FakeTensor([2.0, 4.0, 6.0, 8.0])


def model_of(fn):
    """A problem or candidate module whose Model runs fn."""
    return SimpleNamespace(Model=lambda **_kw: SimpleNamespace(eval=lambda: fn))


class TestBothJudgesAgree(unittest.TestCase):
    """The resident worker judges a kernel during the search, check-multi judges the champion. A rule that one of
    them lacks lets a kernel win the search and fail the re-test."""

    # A failure as each rule reports it. A new rule of the adapter needs its line here.
    FAILURES = {
        "check_raw_outputs_integrity": "INJECTED",
        "compare_tensors": "INJECTED",
        "compare_output_list": ["INJECTED"],
        "verify_atrex_certified_gate": ["INJECTED"],
        "run_corner_checks": (False, "INJECTED"),
        "check_graph_capture": (False, "INJECTED", {}),
    }

    def judge(self, entry, candidate, cases=(1,), kernels=1, built=None, **rules):
        """Runs copies of one kernel through one entry, each on every case; `built` collects the case of every input
        set. Returns (accepted, message) of the last kernel on the last case."""
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.Event.elapsed_time.return_value = 0.001
        torch.is_tensor.side_effect = lambda o: isinstance(o, FakeTensor)
        torch.float32 = FakeTensor.dtype
        torch.save.side_effect = lambda _obj, path: open(path, "w").close()
        want = doubles(FakeTensor([1.0, 2.0, 3.0, 4.0]))
        torch.load.return_value = {"A": [want], "B": [want], "allowed_alias_a": [], "allowed_alias_b": []}
        problem = model_of(doubles)
        built = [] if built is None else built
        problem._make_inputs = lambda case: built.append(case) or {"x": FakeTensor([1.0, 2.0, 3.0, 4.0])}
        passing = {
            "check_raw_outputs_integrity": None,
            "compare_tensors": None,
            "verify_atrex_certified_gate": [],
            "run_corner_checks": (True, ""),
            "check_graph_capture": (True, "", {}),
            "sample_oracle_outputs": ([1.0], [1.0], 0),
            "detect_overlapping_output_indices": set(),
            "extract_triton_compile_metadata": {},
            "preload_gpu_steady": None,
            "load_or_cache_replay_outputs": ([want], True),
        }
        with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as stack:
            shapes = {str(c): {"input_kwargs": {"case": c}} for c in cases}
            for name, doc in (("shapes.json", shapes), ("metadata.json", {"dtype": "float32"})):
                with open(os.path.join(td, name), "w") as f:
                    json.dump(doc, f)
            sources = [os.path.join(td, f"kernel{i}.py") for i in range(kernels)]
            for source in sources:
                with open(source, "w") as f:
                    f.write(f"# {source}")
            requests = [
                {"id": 1, "cases": list(cases), "seed": 99, "samples": 2, "source_path": source, "cache_dir": td} for source in sources
            ]
            argv = [entry, "--problem-dir", td, "--check-graph-capture"]
            if entry == "check-multi":
                argv += ["--source", source, "--cases", ",".join(map(str, cases)), "--seed", "99", "--cache-dir", td, "--ref-dir", td]
            stack.enter_context(mock.patch.dict(sys.modules, {"torch": torch, "triton": None}))
            stack.enter_context(mock.patch.dict(os.environ, {"KARSI_OFF_REF_CACHE_DIR": os.path.join(td, "refs")}))
            stack.enter_context(mock.patch.object(sys, "stdin", io.StringIO("".join(json.dumps(r) + "\n" for r in requests))))
            stack.enter_context(mock.patch.object(
                adapter, "_load_py", side_effect=lambda path, _name: model_of(candidate) if path in sources else problem
            ))
            for name, result in {**passing, **rules}.items():
                stack.enter_context(mock.patch.object(adapter, name, **(
                    {"side_effect": result} if callable(result) else {"return_value": result}
                )))
            out = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            err = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            try:
                adapter.main(argv)
            except SystemExit:
                return False, err.getvalue()
        if entry == "check-multi":
            return True, ""
        reply = json.loads(out.getvalue().splitlines()[-1])
        self.assertTrue(reply["ok"], reply)
        result = reply["results"][str(cases[-1])]
        return result["correct"], f"{result.get('check_stderr', '')} {result.get('corner_error', '')}"

    def test_every_rule_binds_both(self):
        named = {n for n, f in vars(adapter).items() if callable(f) and re.match("(check|verify|compare)_", n)}
        self.assertLessEqual(named, set(self.FAILURES), "a rule without a failure in this test")
        for entry in ("resident", "check-multi"):
            with self.subTest(entry=entry, rule="none"):
                self.assertEqual(self.judge(entry, doubles)[0], True)
            for rule, failure in self.FAILURES.items():
                with self.subTest(entry=entry, rule=rule):
                    accepted, message = self.judge(entry, doubles, **{rule: failure})
                    self.assertFalse(accepted)
                    self.assertIn("INJECTED", message)

    def test_a_kernel_that_breaks_the_call_contract_fails_both(self):
        for candidate, want in ((writes_its_input, "mutated read-only input"), (lambda x: (doubles(x), x), "returned 2 outputs")):
            for entry in ("resident", "check-multi"):
                with self.subTest(entry=entry, want=want):
                    accepted, message = self.judge(entry, candidate)
                    self.assertFalse(accepted)
                    self.assertIn(want, message)

    def test_both_give_the_gate_the_same_workload(self):
        calls, rooms = [], []

        def gate(_prob, _fn, _as_tuple, init_kw, inputs, outs, want, *, label, seed, cache_dir, make_room):
            self.assertTrue(cache_dir)
            rooms.append(make_room)
            if make_room is not None:
                make_room()
            calls.append((init_kw, inputs["x"].vals, outs[0].vals, want[0].vals, label, seed))
            return []

        for entry in ("resident", "check-multi"):
            self.assertEqual(self.judge(entry, doubles, verify_atrex_certified_gate=gate)[0], True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        # Only the worker holds other cases that it can drop.
        self.assertEqual([callable(r) for r in rooms], [True, False])

    def test_the_worker_keeps_the_case_it_makes_room_for(self):
        built, judged = [], []

        def gate(*_args, label, make_room, **_kw):
            judged.append(label)
            if len(judged) == 2:
                make_room()
            return []

        self.judge("resident", doubles, cases=(1, 2), kernels=2, built=built, verify_atrex_certified_gate=gate)
        self.assertEqual(judged, ["case1[A]", "case2[A]"] * 2)
        self.assertGreater(built.count(2), 0)
        self.assertEqual(built.count(1), 2 * built.count(2), "the second kernel needs new inputs of case 1 only")

    def test_changed_inputs_get_no_certificate(self):
        # The certificate of changed inputs would stay in the cache and judge every later kernel.
        gate = mock.Mock(return_value=[])
        for entry in ("resident", "check-multi"):
            self.judge(entry, writes_its_input, verify_atrex_certified_gate=gate)
        gate.assert_not_called()

    def test_the_oracle_samples_what_was_judged(self):
        buffer, sampled = FakeTensor([0.0] * 4), []

        def reuses_its_buffer(x):
            buffer.vals[:] = doubles(x).vals
            return buffer

        def gate(_prob, fn, *_args, **_kw):
            fn(x=FakeTensor([7.0] * 4))
            return []

        def sample(_want, got):
            sampled.append(list(got[0].vals))
            return [1.0], [1.0], 0

        for entry in ("resident", "check-multi"):
            self.judge(entry, reuses_its_buffer, verify_atrex_certified_gate=gate, sample_oracle_outputs=sample)
        self.assertEqual(sampled, [[2.0, 4.0, 6.0, 8.0]] * 4)


if __name__ == "__main__":
    unittest.main()
