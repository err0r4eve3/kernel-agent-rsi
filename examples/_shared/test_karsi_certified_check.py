import gc
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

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

        # A shadow over the CPU limit is not computed on a CPU host
        c_cap = kcc.FastCertificate([x8], [x8], lambda xs: xs, max_cpu_bytes=64)
        self.assertFalse(c_cap.certified)
        self.assertIn("shadow_budget_exceeded", c_cap.error)

    def test_a_key_covers_the_values_and_the_code(self):
        def key(op="op", scale=1.5, last=39, seed=1):
            return kcc.build_input_signature(op, [scale, list(range(39)) + [last]], seed=seed)

        self.assertEqual(key(), key())
        for other in ({"op": "op2"}, {"scale": 2.5}, {"last": 0}, {"seed": 2}):
            with self.subTest(other=other):
                self.assertNotEqual(key(), key(**other))
        with mock.patch.object(kcc, "_CODE_ID", "another version"):
            changed = key()
        self.assertNotEqual(key(), changed)
        torch = kcc._try_import_torch()
        if torch is None:
            return
        # The skew profile keeps the seed, shapes and dtypes of the standard one and draws other values.
        standard, skew = torch.zeros(4, 8), torch.zeros(4, 8)
        skew[3, 7] = 1.0
        self.assertNotEqual(kcc.build_input_signature("op", [standard]), kcc.build_input_signature("op", [skew]))

    def test_a_certificate_does_not_depend_on_what_the_worker_holds(self):
        class Tensor:
            dtype, ndim = "torch.float32", 1

            def __init__(self, elements, place="cuda"):
                self.shape, self.device = (elements,), SimpleNamespace(type=place)

            def numel(self):
                return self.shape[0]

            def is_floating_point(self):
                return True

            def cpu(self):
                return Tensor(self.shape[0], "cpu")

        cuda = SimpleNamespace(mem_get_info=lambda: (10, 100), memory_reserved=lambda: 0, memory_allocated=lambda: 0)
        torch = SimpleNamespace(is_tensor=lambda t: isinstance(t, Tensor), cuda=cuda)
        full = RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB")
        over = MemoryError("the shadow takes more than half of the GPU")
        mixed = RuntimeError("Expected all tensors to be on the same device, but found at least two devices")
        small = Tensor(kcc.MAX_CPU_SHADOW_BYTES // 32)
        large = Tensor(kcc.MAX_CPU_SHADOW_BYTES // 32 + 1)
        for name, arg, worker, results, tried, certified in (
            ("fits", large, True, [None], ["cuda"], True),
            ("fits after the worker made room", large, True, [full, "room", None], ["cuda", "cuda"], True),
            ("fits nowhere", large, True, [full, "room", full], ["cuda", "cuda"], False),
            ("fits nowhere in the re-test", large, False, [full], ["cuda"], False),
            ("takes too much of the card", large, True, [over], ["cuda"], False),
            ("small input but shadow over half of the card", small, True, [over], ["cuda"], False),
            ("small and no room", small, True, [full, "room", full, None], ["cuda", "cuda", "cpu"], True),
            ("small and written for the CPU", small, True, [mixed, None], ["cuda", "cpu"], True),
            ("small on a CPU host", small.cpu(), False, [None], ["cpu"], True),
            ("large on a CPU host", large.cpu(), False, [], [], False),
        ):
            places, script = [], list(results)

            def build(_cert, _torch, args, _refs, _fn, places=places, script=script, **_kw):
                places.append(args[0].device.type)
                result = script.pop(0)
                if result is not None:
                    raise result
                return [("lo", "hi", "fin", "ref")], [4.0]

            def make_room(script=script):
                self.assertEqual(script.pop(0), "room")

            with self.subTest(name), mock.patch.object(kcc, "_try_import_torch", return_value=torch), \
                    mock.patch.object(kcc.FastCertificate, "_build", build):
                cert = kcc.FastCertificate([arg], [arg], None, make_room=make_room if worker else None)
                self.assertEqual((places, script, cert.certified, bool(cert.error)), (tried, [], certified, not certified))

    def test_only_a_shortage_that_others_cause_is_tried_again(self):
        arg = SimpleNamespace(shape=(1 << 30,), dtype="torch.float32", ndim=1, device=SimpleNamespace(type="cuda"),
                              numel=lambda: 1 << 30, is_floating_point=lambda: True)
        for name, free, held_back, builds in (("another process", 30, 10, 2), ("the shadow itself", 30, 20, 1)):
            cuda = SimpleNamespace(mem_get_info=lambda free=free: (free, 100), memory_reserved=lambda n=held_back: n + 5,
                                   memory_allocated=lambda: 5, empty_cache=lambda: None)
            torch = SimpleNamespace(is_tensor=lambda t: t is arg, cuda=cuda)
            cache = kcc.CertifiedIntervalCache()
            with self.subTest(name), mock.patch.object(kcc, "_try_import_torch", return_value=torch), \
                    mock.patch.object(kcc.FastCertificate, "_build", side_effect=RuntimeError("out of memory")) as build:
                for _ in range(2):
                    self.assertFalse(cache.get_or_create("k", [arg], [arg], None).certified)
                self.assertEqual(build.call_count, builds)

    def test_a_shadow_over_half_of_the_card_gives_no_certificate(self):
        torch = kcc._try_import_torch()
        if torch is None or not torch.cuda.is_available():
            self.skipTest("no GPU")
        x = torch.randn(512, 512, device="cuda")
        for card, want in ((1 << 40, ""), (1 << 20, "more than half of the GPU")):
            properties = SimpleNamespace(total_memory=card)
            with self.subTest(card=card), mock.patch.object(torch.cuda, "get_device_properties", return_value=properties):
                cert = kcc.FastCertificate([x], [x @ x.T], lambda xs: [xs[0] @ xs[0].T], max_cpu_bytes=0)
                self.assertIn(want, cert.error)
                self.assertEqual(cert.certified, not want, cert.error)

    def test_a_shadow_that_cannot_fit_is_not_started(self):
        """A card that is nearly full can hang, without an error, under WSL."""
        torch = kcc._try_import_torch()
        if torch is None or not torch.cuda.is_available():
            self.skipTest("no GPU")
        x = torch.randn(512, 512, device="cuda")  # 2 MiB in fp64
        for name, reads_a_value, want in (("sizes tell", False, {"meta"}), ("a value is read first", True, {"meta", "cuda"})):
            places, room = set(), mock.Mock()

            def shadow(xs, places=places, reads_a_value=reads_a_value):
                places.add(xs[0].device.type)
                if reads_a_value:
                    float(xs[0].sum())
                return [xs[0] @ xs[0].T]

            card = SimpleNamespace(total_memory=16 << 20)
            with self.subTest(name), mock.patch.object(torch.cuda, "get_device_properties", return_value=card):
                cert = kcc.FastCertificate([x], [x @ x.T], shadow, max_cpu_bytes=0, make_room=room)
                self.assertIn("more than half of the GPU", cert.error)
                self.assertEqual((places, cert.certified, cert.crowded_out), (want, False, False))
                room.assert_not_called()

    def test_the_least_need_counts_what_is_alive_at_once(self):
        torch = kcc._try_import_torch()
        if torch is None:
            self.skipTest("PyTorch not installed")
        n = 1 << 42  # 16 TiB in fp32: no host could run any of this
        x = torch.empty(n, device="meta")

        def reads_a_value(a):
            y = a[0] + 1
            float(y.sum())
            return torch.cat([y] * 8)

        for name, run, want in (
            ("both results", lambda a: [a[0] + 1, a[0] * 2], 8 * n),
            ("one after the other", lambda a: [(a[0] + 1).sum(), (a[0] * 2).sum()], 4 * n + 8),
            ("a view of the argument", lambda a: a[0].view(2, -1).t(), 0),
            ("the argument in place", lambda a: a[0].add_(1), 0),
            ("until a value is read", reads_a_value, 4 * n + 4),
        ):
            with self.subTest(name):
                self.assertEqual(kcc.least_gpu_bytes(run, [x]), want)

    def test_the_least_need_is_not_above_the_real_one(self):
        """A bound that is too high would take a certificate away."""
        torch = kcc._try_import_torch()
        if torch is None or not torch.cuda.is_available():
            self.skipTest("no GPU")
        x, ids = torch.randn(512, 1024, device="cuda"), torch.arange(512, device="cuda")

        def in_place(xs):
            return [xs[0].mul_(2.0).add_(1.0)]

        for name, args, shadow in (
            ("contraction", [x], lambda xs: [xs[0] @ xs[0].T]),
            ("attention", [x.view(1, 4, 512, 256)], lambda xs: [torch.nn.functional.scaled_dot_product_attention(xs[0], xs[0], xs[0])]),
            ("softmax and a view", [x], lambda xs: [torch.softmax(xs[0], -1).t()]),
            ("expanded output", [x], lambda xs: [xs[0].sum(0, keepdim=True).expand(512, -1)]),
            ("in place", [x], in_place),
            ("fp64 input", [x.double()], lambda xs: [xs[0] + 1.0]),
            ("integer input", [x, ids], lambda xs: [xs[0][xs[1].flip(0)]]),
        ):
            with self.subTest(name), mock.patch.object(kcc, "least_gpu_bytes", side_effect=kcc.least_gpu_bytes) as least:
                found = []
                least.side_effect = lambda *a, real=least.side_effect: found.append(real(*a)) or found[-1]
                ref = [t.float() for t in shadow([a.clone() for a in args])]
                held = torch.cuda.memory_allocated()
                cert = kcc.FastCertificate(args, ref, shadow, max_cpu_bytes=0)
                taken = torch.cuda.max_memory_allocated() - held
                self.assertTrue(cert.certified, cert.error)
                self.assertLessEqual(found[0], taken)
                self.assertGreater(found[0], taken // 2)

    def test_nothing_of_the_shadow_outlives_it(self):
        torch = kcc._try_import_torch()
        if torch is None:
            self.skipTest("PyTorch not installed")

        def tensors():
            return {id(o) for o in gc.get_objects() if torch.is_tensor(o)}

        x = torch.randn(8, 64)
        ref = [x @ x.T]
        gc.collect()
        gc.disable()  # a worker can run for minutes before Python collects cycles
        try:
            before = tensors()
            cert = kcc.FastCertificate([x], ref, lambda xs: [torch.softmax(xs[0] @ xs[0].T, -1).log() + 1.0 - 1.0])
            left = len(tensors() - before)
        finally:
            gc.enable()
        self.assertLessEqual(left, sum(len(it) for it in cert.items if it))

    def test_only_a_large_certificate_moves_to_host_memory(self):
        class Tensor:
            def __init__(self, size, place="gpu"):
                self.size, self.place = size, place

            def numel(self):
                return self.size

            def element_size(self):
                return 1

            def cpu(self):
                return Tensor(self.size, "host")

        torch = SimpleNamespace(is_tensor=lambda t: isinstance(t, Tensor), cuda=mock.Mock())
        for size, want in ((kcc.MAX_CERT_BYTES_ON_GPU // 8, "gpu"), (kcc.MAX_CERT_BYTES_ON_GPU, "host")):
            cert = kcc.FastCertificate.__new__(kcc.FastCertificate)
            cert.items = [tuple(Tensor(size) for _ in range(4)), None, (None, None, Tensor(1), Tensor(1))]
            with mock.patch.object(kcc, "_try_import_torch", return_value=torch):
                cert.release_gpu()
            self.assertEqual({t.place for it in cert.items if it for t in it if t}, {want})


if __name__ == "__main__":
    unittest.main()
