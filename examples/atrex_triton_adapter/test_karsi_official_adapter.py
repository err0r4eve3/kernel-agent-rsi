#!/usr/bin/env python3
"""Unit tests for karsi_official_adapter.py metadata extraction & parameter corner probes."""
import os
import tempfile
import unittest
from types import SimpleNamespace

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
        stride_err = adapter.check_raw_outputs_integrity((x.t(),), {}, [{"output_index": 0, "layout": "contiguous"}])
        self.assertIsNotNone(stride_err)
        self.assertIn("output_layout:", stride_err)


if __name__ == "__main__":
    unittest.main()
