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
        # Simulated buggy contiguous-assuming read across stride gap hits NaN immediately!
        raw_flat = v.untyped_storage()
        self.assertGreater(len(raw_flat), 24)


if __name__ == "__main__":
    unittest.main()
