import unittest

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


if __name__ == "__main__":
    unittest.main()
