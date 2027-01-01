import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import karsi_certified_check as kcc
import karsi_certified_gate as kcg


class TestKarsiCertifiedGate(unittest.TestCase):
    def test_polymorphic_and_flashinfer_adapter_gates_catch_bf16_truncation(self):
        torch = kcc._try_import_torch()
        if torch is None:
            ok_stub, excess_stub = kcg.verify_polymorphic_certified_pair(
                lambda x: x,
                {"x": object()},
                object(),
                object(),
                lambda g, w, atol=1e-2, rtol=1e-2: (True, 0.0),
            )
            self.assertTrue(ok_stub)
            self.assertEqual(excess_stub, 0.0)
            self.assertEqual(
                kcg.verify_flashinfer_certified_gate(
                    {"name": "stub"},
                    {"x": object()},
                    {"x": object()},
                    [object()],
                    lambda x: x,
                    lambda out, _d: (out,),
                ),
                [],
            )
            return

        torch.manual_seed(9)
        q = torch.randn(4, 32, dtype=torch.bfloat16)
        k = torch.randn(32, 32, dtype=torch.bfloat16)
        v = torch.randn(32, 32, dtype=torch.bfloat16)

        def ref_fn(q, k, v):
            p = torch.softmax((q.float() @ k.float().T) * (32 ** -0.5), dim=-1)
            return (p @ v.float()).to(q.dtype)

        want = ref_fn(q, k, v)
        p_trunc = torch.softmax((q.float() @ k.float().T) * (32 ** -0.5), dim=-1).to(torch.bfloat16)
        bad_out = (p_trunc.float() @ v.float()).to(torch.bfloat16)

        def loose_cmp(got, w, atol=2e-2, rtol=2e-2):
            return bool(torch.allclose(got.float(), w.float(), atol=atol, rtol=rtol)), 0.01

        ok_clean, _ = kcg.verify_polymorphic_certified_pair(
            ref_fn, {"q": q, "k": k, "v": v}, want.clone(), want, loose_cmp, atol=2e-2, rtol=2e-2
        )
        self.assertTrue(ok_clean)
        ok_bad, excess = kcg.verify_polymorphic_certified_pair(
            ref_fn, {"q": q, "k": k, "v": v}, bad_out, want, loose_cmp, atol=2e-2, rtol=2e-2
        )
        self.assertFalse(ok_bad)
        self.assertGreater(excess, 0.0)

    def test_flashinfer_gate_catches_cross_tensor_stride_mixup(self):
        torch = kcc._try_import_torch()
        if torch is None:
            self.assertEqual(kcc.build_inner_strided_micro_views([1, 2]), [1, 2])
            self.assertEqual(kcc.build_prime_tail_micro_views([1, 2]), [1, 2])
            return
        defn = {
            "name": "kv_combine_test",
            "inputs": {"k": {"shape": [8, 8], "dtype": "float32"}, "v": {"shape": [8, 8], "dtype": "float32"}},
            "outputs": {"o": {"shape": [8, 8], "dtype": "float32"}},
            "reference": "import torch\ndef run(k, v):\n    return k + v\n",
        }
        k = torch.ones(8, 8, dtype=torch.float32)
        v = torch.ones(8, 8, dtype=torch.float32) * 3.0
        clean_out = [k + v]

        # Simulated `claude-opus-4-1_triton_28277f` bug: indexing `v`'s underlying storage with `k.stride()`!
        def buggy_cross_stride_cand(k, v):
            v_wrong = torch.as_strided(v, size=v.shape, stride=k.stride(), storage_offset=v.storage_offset())
            return k + v_wrong

        # Simulated unmasked power-of-two tail tile bug: rounds M up to multiple of 4 and reads trailing NaN row!
        def buggy_unmasked_tail_cand(k, v):
            m = k.shape[0]
            if m % 4 != 0:
                m_up = ((m + 3) // 4) * 4
                k_over = torch.as_strided(k, size=(m_up, k.shape[1]), stride=k.stride(), storage_offset=k.storage_offset())
                leak = k_over[m:].sum() * 0.0
                return (k + v) + leak
            return k + v

        errs_clean = kcg.verify_flashinfer_certified_gate(
            defn, {"k": k, "v": v}, {}, clean_out, lambda k, v: k + v, lambda o, _d: (o,)
        )
        self.assertEqual(errs_clean, [])

        errs_buggy = kcg.verify_flashinfer_certified_gate(
            defn, {"k": k, "v": v}, {}, clean_out, buggy_cross_stride_cand, lambda o, _d: (o,)
        )
        self.assertTrue(
            any("nan_gap" in e for e in errs_buggy),
            f"expected cross-tensor stride mixup to hit NaN gap, got {errs_buggy}",
        )

        errs_tail = kcg.verify_flashinfer_certified_gate(
            defn, {"k": k, "v": v}, {}, clean_out, buggy_unmasked_tail_cand, lambda o, _d: (o,)
        )
        self.assertTrue(
            any("prime_tail" in e for e in errs_tail),
            f"expected unmasked power-of-two tail overread to fail prime_tail probe, got {errs_tail}",
        )

    def test_a_missing_certificate_is_named_once(self):
        def make_room():
            pass

        for certified, error, want in (
            (True, "", []),
            (False, "no fp64", ["missing (no fp64)"]),
            (False, "", ["missing (the reference output is outside it)"]),
        ):
            cert = SimpleNamespace(certified=certified, error=error)
            cache = SimpleNamespace(misses=0)

            def get_or_create(*_args, cache=cache, cert=cert, **kw):
                self.assertIs(kw["make_room"], make_room)
                cache.misses = 1  # the first call builds it, the second finds it
                return cert

            cache.get_or_create = get_or_create
            with self.subTest(want=want), mock.patch.object(kcg, "_cache_for_dir", return_value=cache), \
                    mock.patch.object(kcg, "_try_import_torch", return_value=SimpleNamespace(is_tensor=lambda _t: False)), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                for _ in range(2):
                    self.assertIs(kcg._certificate("", "op", [1.0], [], lambda a: a, 0, "case1[A]", make_room), cert)
                lines = err.getvalue().splitlines()
                self.assertEqual(len(lines), len(want))
                for line, text in zip(lines, want):
                    self.assertTrue(line.startswith("case1[A] ") and text in line, line)

    def test_the_worker_makes_room_for_the_references_too(self):
        class Tensor:
            def __init__(self, device):
                self.device = device

            def to(self, device):
                if full:
                    raise RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB")
                return Tensor(device)

        full = [True]
        cert = SimpleNamespace(certified=True, error="")
        cache = mock.Mock(misses=0)
        cache.get_or_create.return_value = cert
        call = ("", "op", [Tensor("cuda")], [Tensor("cpu")], None, 0, "case1[A]")
        with mock.patch.object(kcg, "_cache_for_dir", return_value=cache), \
                mock.patch.object(kcg, "_try_import_torch", return_value=SimpleNamespace(is_tensor=lambda t: isinstance(t, Tensor))), \
                mock.patch.object(kcg, "build_input_signature", return_value="key"):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                kcg._certificate(*call)
            self.assertIs(kcg._certificate(*call, full.clear), cert)
        self.assertEqual(cache.get_or_create.call_args.args[2][0].device, "cuda")

    def test_the_polymorphic_check_follows_a_certificate_to_host_memory(self):
        class Tensor:
            def __init__(self, device):
                self.device = device

            def is_floating_point(self):
                return True

            def to(self, device):
                return Tensor(device)

        seen = []
        cert = SimpleNamespace(
            certified=True, error="", items=[(None, None, None, Tensor("cpu"))],
            accepts=lambda outs: seen.append(outs[0].device), violation_summary=lambda _outs: {"max_interval_excess": 0.5},
        )
        with mock.patch.object(kcg, "_certificate", return_value=cert), mock.patch.object(kcg, "_is_real_torch", return_value=True), \
                mock.patch.object(kcg, "_try_import_torch", return_value=SimpleNamespace(is_tensor=lambda t: isinstance(t, Tensor))):
            got = kcg.verify_polymorphic_certified_pair(
                lambda x: x, {"x": Tensor("cuda")}, Tensor("cuda"), Tensor("cuda"), lambda *_a, **_kw: (True, 0.0)
            )
        self.assertEqual((seen, got), (["cpu"], (False, 0.5)))

    def test_build_judge_contract_and_precision_probe(self):
        class FakeTensor:
            def __init__(self, dtype, shape):
                self.dtype, self.shape = dtype, shape

        fake_torch = SimpleNamespace(
            is_tensor=lambda t: isinstance(t, FakeTensor),
            float32="torch.float32",
            float64="torch.float64",
        )
        with mock.patch.object(kcg, "_try_import_torch", return_value=fake_torch):
            doc = kcg.build_judge_contract(
                [FakeTensor("torch.bfloat16", (4, 128)), FakeTensor("torch.int64", (4, 8))],
                atol=1e-2,
                rtol=1e-2,
                adversarial_checks=["query_A_and_B", "strided_nan_gap"],
                precision_probe={"has_matmul": True, "single_bf16": "fail", "dual_bf16": "pass"},
                case_id=1,
            )
        self.assertEqual(doc["outputs"][0], {"name": "out0", "dtype": "bfloat16", "shape": [4, 128], "case": 1})
        self.assertEqual(doc["outputs"][1]["dtype"], "int64")
        self.assertIn("exact (zero tolerance)", doc["tolerances"][1])
        self.assertEqual(doc["adversarial_checks"], ["query_A_and_B", "strided_nan_gap"])
        self.assertEqual(doc["precision_probe"]["single_bf16"], "fail")
        self.assertEqual(doc["precision_probe"]["dual_bf16"], "pass")

        torch = kcg._try_import_torch()
        if torch is None:
            return
        # 1. Elementwise op reports has_matmul=False
        x = torch.randn(4, 16, dtype=torch.bfloat16)
        no_mm = kcg.probe_bf16_matmul_precision(lambda xs: [xs[0] + 1.0], [x], [x + 1.0], None)
        self.assertFalse(no_mm["has_matmul"])

        # 2. FP32 intermediate matmul (like attention Q/P): single-BF16 fails certified interval, dual-BF16 passes
        torch.manual_seed(7)
        a = torch.randn(8, 128, dtype=torch.float32)
        b = torch.randn(128, 64, dtype=torch.float32)
        ref_fn = lambda xs: [(xs[0].float() @ xs[1].float()).to(torch.bfloat16)]
        sh_fn = lambda xs: [xs[0] @ xs[1]]
        probe = kcg.probe_bf16_matmul_precision(
            ref_fn, [a, b], ref_fn([a, b]), sh_fn, atol=1e-2, rtol=1e-2, seed=7, op_id="test_mm_bf16"
        )
        self.assertTrue(probe["has_matmul"])
        self.assertEqual(probe["single_bf16"], "fail", probe)
        self.assertNotIn("0.0% ", probe["single_bf16_detail"], probe)
        self.assertEqual(probe["dual_bf16"], "pass", probe)


if __name__ == "__main__":
    unittest.main()
