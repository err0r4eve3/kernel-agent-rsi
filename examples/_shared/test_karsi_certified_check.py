import tempfile
import time
import unittest

import karsi_certified_check as kcc


class TestKarsiCertifiedCheck(unittest.TestCase):
    def test_ast_fp64_promoter_preserves_bitcast_view(self):
        src = (
            "def ref(x):\n"
            "    a = x.to(torch.float32)\n"
            "    b = a.bfloat16()\n"
            "    c = x.view(torch.bfloat16)\n"
            "    return b.float(), c\n"
        )
        out = kcc.promote_reference_source_to_fp64(src)
        self.assertIn("torch.float64", out)
        self.assertIn("a.double()", out)
        self.assertIn("x.view(torch.bfloat16)", out)

    def test_certified_interval_catches_bf16_truncation_and_long_gemm_passes(self):
        torch = kcc._try_import_torch()
        if torch is None:
            self.skipTest("PyTorch not installed")

        torch.manual_seed(42)
        # 1. Softmax-weighted attention value accumulation in fp32 -> bf16 output
        q = torch.randn(4, 32, dtype=torch.bfloat16)
        k = torch.randn(32, 32, dtype=torch.bfloat16)
        v = torch.randn(32, 32, dtype=torch.bfloat16)

        def ref_attn(xs):
            qf, kf, vf = xs[0].float(), xs[1].float(), xs[2].float()
            p = torch.softmax((qf @ kf.T) * (32 ** -0.5), dim=-1)
            return [(p @ vf).to(xs[0].dtype)]

        def shadow_attn(xs):
            qd, kd, vd = xs[0], xs[1], xs[2]
            p = torch.softmax((qd @ kd.T) * (32 ** -0.5), dim=-1)
            return [p @ vd]

        ref_out = ref_attn([q, k, v])
        cache = kcc.CertifiedIntervalCache(max_entries=16)
        sig = kcc.build_input_signature("attn_op", [q, k, v], seed=7)
        cert = cache.get_or_create(sig, [q, k, v], ref_out, shadow_attn, seed=7, compute_metrics=True)
        self.assertTrue(cert.certified, cert.error)
        self.assertGreaterEqual(cert.distinct_estimate, 16)

        # Clean equivalent reordering passes with 0 false positives
        clean_cand = [((torch.softmax((q.float() @ k.float().T) / 5.656854249492381, dim=-1)) @ v.float()).to(torch.bfloat16)]
        self.assertTrue(cert.accepts(clean_cand))

        # Subtle real bug (Gemini-2.5-Pro paged attention class): premature downcast of `p` to bf16 before `@ v`
        # Passes standard 1e-2 allclose, MUST be caught by certified interval!
        p_bf16 = torch.softmax((q.float() @ k.float().T) * (32 ** -0.5), dim=-1).to(torch.bfloat16)
        buggy_cand = [(p_bf16.float() @ v.float()).to(torch.bfloat16)]
        self.assertTrue(torch.allclose(ref_out[0].float(), buggy_cand[0].float(), atol=2e-2, rtol=2e-2))
        self.assertFalse(cert.accepts(buggy_cand))
        diag = cert.violation_summary(buggy_cand)
        self.assertEqual(diag["reason"], "outside_certified_interval")
        self.assertGreater(diag["bad_elements"], 0)

        # 2. Long-accumulation FP16 GEMM (K = 4096) certifies cleanly without falling back
        a_gemm = torch.randn(8, 4096, dtype=torch.float16)
        b_gemm = torch.randn(4096, 16, dtype=torch.float16)
        ref_gemm = [(a_gemm.float() @ b_gemm.float()).to(torch.float16)]
        cert_gemm = kcc.FastCertificate(
            [a_gemm, b_gemm],
            ref_gemm,
            lambda xs: [xs[0] @ xs[1]],
            seed=11,
        )
        self.assertEqual(cert_gemm.accum_k, 4096)
        self.assertTrue(cert_gemm.certified, cert_gemm.error)
        # Blocked split-K accumulation in fp32 -> fp16 passes cleanly
        acc = torch.zeros(8, 16, dtype=torch.float32)
        for s in range(0, 4096, 256):
            acc = acc + a_gemm[:, s : s + 256].float() @ b_gemm[s : s + 256, :].float()
        self.assertTrue(cert_gemm.accepts([acc.to(torch.float16)]))

        # 3. Cached speedup verification (>50x faster on cache hit vs shadow build)
        with tempfile.TemporaryDirectory() as td:
            dcache = kcc.CertifiedIntervalCache(max_entries=16, cache_dir=td)
            t0 = time.perf_counter()
            c1 = dcache.get_or_create("gemm_k4096", [a_gemm, b_gemm], ref_gemm, lambda xs: [xs[0] @ xs[1]], seed=11)
            build_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            for _ in range(50):
                c_hit = dcache.get_or_create("gemm_k4096", [a_gemm, b_gemm], ref_gemm, lambda xs: [xs[0] @ xs[1]], seed=11)
                self.assertTrue(c_hit.accepts(ref_gemm))
            hit_avg_ms = ((time.perf_counter() - t1) * 1000.0) / 50.0
            self.assertTrue(c1.certified)
            self.assertEqual(dcache.misses, 1)
            self.assertEqual(dcache.hits, 50)
            self.assertLess(hit_avg_ms, build_ms * 0.1)

    def test_tree_reduction_depth_and_roundoff_stdlib_invariants(self):
        self.assertEqual(kcc.effective_tree_reduction_depth(64), 64.0)
        d_4k = kcc.effective_tree_reduction_depth(4096)
        self.assertGreater(d_4k, 64.0)
        self.assertLess(d_4k, 4096.0)
        d_big = kcc.effective_tree_reduction_depth(67_108_864)
        self.assertGreater(d_big, d_4k)
        self.assertLess(d_big, 2000.0)
        self.assertEqual(kcc.dtype_unit_roundoff("torch.bfloat16"), 2.0 ** -8)
        self.assertEqual(kcc.dtype_unit_roundoff("torch.float16"), 2.0 ** -11)

    def test_adversarial_strided_micro_views_poison_gaps_with_nan(self):
        torch = kcc._try_import_torch()
        if torch is None:
            self.skipTest("PyTorch not installed")
        x = torch.ones(3, 8, dtype=torch.float32)
        views = kcc.build_adversarial_micro_views([x], pad_pitch=5)
        v = views[0]
        self.assertEqual(tuple(v.shape), (3, 8))
        self.assertFalse(v.is_contiguous())
        self.assertGreater(v.stride(0), 8)
        self.assertTrue(bool(torch.isfinite(v).all()))
        raw_flat = v.untyped_storage()
        self.assertGreater(len(raw_flat), 24)

        # Heterogeneous inner strides (2 vs 3) guarantee `k.stride() != v.stride()`
        k = torch.ones(4, 8, dtype=torch.float32)
        v2 = torch.ones(4, 8, dtype=torch.float32) * 2.0
        in_views = kcc.build_inner_strided_micro_views([k, v2])
        kv, vv = in_views[0], in_views[1]
        self.assertEqual(tuple(kv.shape), (4, 8))
        self.assertEqual(tuple(vv.shape), (4, 8))
        self.assertNotEqual(kv.stride(-1), vv.stride(-1))
        self.assertNotEqual(kv.stride(0), vv.stride(0))
        self.assertTrue(bool(torch.isfinite(kv).all() and torch.isfinite(vv).all()))

        # Large-N Frobenius norm (N = 262,144): tree-bounded depth catches bf16 lowp & trunc while accepting legal 16-way split
        torch.manual_seed(101)
        xf_in = torch.randn(16, 128, 128, dtype=torch.bfloat16)
        ref_fro = lambda xs: [(xs[0].float() / torch.norm(xs[0].float())).to(torch.bfloat16)]
        shadow_fro = lambda xs: [xs[0] / torch.norm(xs[0])]
        cert_fro = kcc.FastCertificate([xf_in], ref_fro([xf_in]), shadow_fro, seed=3, op_noise=True)
        self.assertTrue(cert_fro.certified, cert_fro.error)
        parts = [c.pow(2).sum() for c in xf_in.float().chunk(16, dim=0)]
        legal_cand = [(xf_in.float() / sum(reversed(parts)).sqrt()).to(torch.bfloat16)]
        self.assertTrue(cert_fro.accepts(legal_cand))
        buggy_fro = [(xf_in.float() / torch.norm(xf_in.float()).to(torch.bfloat16).float()).to(torch.bfloat16)]
        raw_f32 = xf_in.float() / torch.norm(xf_in.float())
        trunc_fro = [((raw_f32.contiguous().view(torch.int32) & -65536).view(torch.float32)).to(torch.bfloat16)]
        self.assertFalse(cert_fro.accepts(buggy_fro))
        self.assertFalse(cert_fro.accepts(trunc_fro))

        # Catastrophic cancellation GEMM (`|y| == 0` while `||A||*||B|| >> 0` at K = 2048)
        half_a = torch.randn(4, 1024, dtype=torch.float16)
        a_cancel = torch.cat([half_a, -half_a], dim=-1)
        half_b = torch.randn(1024, 8, dtype=torch.float16)
        b_cancel = torch.cat([half_b, half_b], dim=0)
        ref_cancel = [(a_cancel.float() @ b_cancel.float()).to(torch.float16)]
        cert_cancel = kcc.FastCertificate([a_cancel, b_cancel], ref_cancel, lambda xs: [xs[0] @ xs[1]], seed=5)
        self.assertTrue(cert_cancel.certified, cert_cancel.error)
        rev_cancel = [(a_cancel.flip(-1).float() @ b_cancel.flip(-2).float()).to(torch.float16)]
        self.assertTrue(cert_cancel.accepts(rev_cancel))

        # Prime-tail micro-view slices power-of-two batch M=8 -> prime M=7 with NaN-poisoned trailing storage
        x8 = torch.ones(8, 16, dtype=torch.float32)
        pt_views = kcc.build_prime_tail_micro_views([x8], pad_tail_rows=4)
        self.assertIsNotNone(pt_views)
        pt0 = pt_views[0]
        self.assertEqual(tuple(pt0.shape), (7, 16))
        self.assertTrue(bool(torch.isfinite(pt0).all()))
        overread = torch.as_strided(pt0, size=(8, 16), stride=pt0.stride(), storage_offset=0)
        self.assertTrue(bool(torch.isnan(overread[7]).all()))

        # CPU explicit max_shadow_bytes cap is enforced directly without silent 32 GiB escalation
        c_cap = kcc.FastCertificate([x8], [x8], lambda xs: xs, max_shadow_bytes=64)
        self.assertFalse(c_cap.certified)
        self.assertIn("shadow_budget_exceeded", c_cap.error)


if __name__ == "__main__":
    unittest.main()
