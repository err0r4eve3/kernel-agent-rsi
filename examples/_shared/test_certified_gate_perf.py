import os
import tempfile
import unittest

from karsi_certified_check import _try_import_torch
from karsi_certified_gate import _cache_for_dir as cert_cache_for_dir, verify_flashinfer_certified_gate


class TestCertifiedGatePerfAndCache(unittest.TestCase):
    def test_cert_cache_for_dir_memoizes_directory_instances(self):
        with tempfile.TemporaryDirectory() as td:
            c1 = cert_cache_for_dir(td)
            c2 = cert_cache_for_dir(os.path.join(td, "."))
            self.assertIs(c1, c2)

    def test_flashinfer_gate_reuses_precomputed_ref_outs_a_and_disk_cache(self):
        torch = _try_import_torch()
        if torch is None or getattr(torch, "_mock_name", "") != "":
            self.assertEqual(
                verify_flashinfer_certified_gate(
                    {"name": "stub"},
                    {"x": object()},
                    {"x": object()},
                    [object()],
                    str,
                    tuple,
                    ref_outs_a=[object()],
                ),
                [],
            )
            return

        # Reference raises if unpromoted eager run() is re-executed on float32 inputs
        # after we pass precomputed ref_outs_a and disable micro-view probes.
        ref_src = (
            "import torch\n"
            "def run(x, w):\n"
            "    if x.element_size() == 4:\n"  # the fp64 copy of this source would compare with float64
            "        raise RuntimeError('unpromoted eager ref_run should not run when ref_outs_a is supplied')\n"
            "    return torch.matmul(x, w)\n"
        )
        defn = {
            "name": "test_mm_cert",
            "inputs": {"x": {}, "w": {}},
            "outputs": {"y": {}},
            "reference": ref_src,
        }
        g = torch.Generator().manual_seed(7)
        x = torch.randn((8, 16), generator=g, dtype=torch.float32)
        w = torch.randn((16, 8), generator=g, dtype=torch.float32)
        ref_y = torch.matmul(x, w)

        with tempfile.TemporaryDirectory() as td:
            errs = verify_flashinfer_certified_gate(
                defn,
                {"x": x, "w": w},
                {"x": x},
                [ref_y.clone()],
                lambda x, w: torch.matmul(x, w),
                lambda out, _: [out],
                ref_outs_a=[ref_y.clone()],
                seed=42,
                cache_dir=td,
                probes_enabled=False,
            )
            self.assertEqual(errs, [])
            pkl_files = [f for f in os.listdir(td) if f.startswith("cert-") and f.endswith(".pkl")]
            self.assertEqual(len(pkl_files), 1)

            # Corrupt output must still be caught when hitting the memoized/disk certificate!
            bad_y = ref_y.clone()
            bad_y[0, 0] += 5.0
            bad_errs = verify_flashinfer_certified_gate(
                defn,
                {"x": x, "w": w},
                {"x": x},
                [bad_y],
                lambda x, w: bad_y,
                lambda out, _: [out],
                ref_outs_a=[ref_y.clone()],
                seed=42,
                cache_dir=td,
                probes_enabled=False,
            )
            self.assertEqual(len(bad_errs), 1)
            self.assertIn("certified_interval[A]", bad_errs[0])


if __name__ == "__main__":
    unittest.main()
