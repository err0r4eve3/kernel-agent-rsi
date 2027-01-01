"""Unit tests for shared native C++ dual-track helpers (no GPU required)."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import karsi_native_cpp  # noqa: E402
from karsi_native_cpp import (  # noqa: E402
    _validate_flags,
    build_cached_inline,
    build_native_flags,
    compile_cache_key,
    detect_triton_stagnation,
    extract_native_resource_summary,
    strip_eval_secrets,
)


class TestKarsiNativeCpp(unittest.TestCase):
    def test_build_flags_and_unsafe_rejection(self) -> None:
        cuda = build_native_flags("cuda")
        self.assertIn("-Xptxas=-v", cuda["extra_cuda_cflags"])
        hip = build_native_flags("hip", arch_target="gfx1100")
        self.assertIn("-Rpass-analysis=kernel-resource-usage", hip["extra_cuda_cflags"])
        self.assertIn("-save-temps", hip["extra_cuda_cflags"])
        maca = build_native_flags("maca", arch_target="xcore1500")
        self.assertIn("--dlink-asm", maca["extra_cuda_cflags"])
        self.assertIn("-metaxgpu-force-global-saddr=1", maca["extra_cuda_cflags"])
        with self.assertRaises(ValueError):
            _validate_flags(["-O3", "-Wl,--rpath=/tmp"])

    def test_cache_key_deterministic_and_sensitive(self) -> None:
        k1 = compile_cache_key("a", "b", ["f"], ["-O3"], ["-Xptxas=-v"], "cuda")
        k2 = compile_cache_key("a", "b", ["f"], ["-O3"], ["-Xptxas=-v"], "cuda")
        k3 = compile_cache_key("a2", "b", ["f"], ["-O3"], ["-Xptxas=-v"], "cuda")
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_cached_inline_rebuilds_when_header_or_toolchain_changes(self) -> None:
        builds = []

        def load_inline(name, build_directory, **_kw):
            builds.append(name)
            so = os.path.join(build_directory, "ext.so")
            with open(so, "w", encoding="utf-8") as fh:
                fh.write("binary")
            return types.SimpleNamespace(__file__=so)

        gpu = types.SimpleNamespace(name="GPU A", major=8, minor=9)
        torch = types.ModuleType("torch")
        torch.__version__ = "2.9.0"
        torch.version = types.SimpleNamespace(cuda="12.8", hip=None)
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1, get_device_properties=lambda _i: gpu
        )
        ext = types.ModuleType("torch.utils.cpp_extension")
        ext.load_inline = load_inline
        modules = {"torch": torch, "torch.utils": types.ModuleType("torch.utils"), "torch.utils.cpp_extension": ext}

        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, modules), mock.patch.dict(
            os.environ, {}
        ), mock.patch.object(karsi_native_cpp, "load_extension_artifact", return_value=object()):
            for var in ("PYTORCH_ROCM_ARCH", "TORCH_CUDA_ARCH_LIST", "PYTORCH_NVCC"):
                os.environ.pop(var, None)
            inc = os.path.join(td, "inc")
            os.makedirs(inc)

            def write(name, text, mode=0o644):
                path = os.path.join(inc, name)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.chmod(path, mode)
                return path

            def build(backend="cuda", arch=""):
                return build_cached_inline(
                    "op", '#include "outer.h"\n', cache_dir=os.path.join(td, "cache"), backend=backend,
                    arch_target=arch, extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-I" + inc],
                )["cache_hit"]

            def assert_rebuilds_once(what):
                with self.subTest(what):
                    self.assertFalse(build())
                    self.assertTrue(build())

            write("outer.h", '#include "inner.h"\n')
            write("inner.h", "#define N 1\n")
            os.environ["PYTORCH_NVCC"] = write("nvcc", "#!/bin/sh\necho release 12.8\n", 0o755)
            assert_rebuilds_once("first build")
            write("inner.h", "#define N 2\n")
            assert_rebuilds_once("nested header")
            torch.__version__ = "2.10.0"
            assert_rebuilds_once("torch version")
            gpu.minor = 0
            assert_rebuilds_once("visible GPU")
            os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
            assert_rebuilds_once("build environment")
            os.environ["PYTORCH_NVCC"] = write("nvcc-next", "#!/bin/sh\necho release 13.0\n", 0o755)
            assert_rebuilds_once("device compiler")
            # The first HIP build exports PYTORCH_ROCM_ARCH; that alone must not cause a second build.
            self.assertFalse(build("hip", "gfx1100"))
            self.assertTrue(build("hip", "gfx1100"))
        self.assertEqual(len(builds), 7)

    def test_extract_resources_all_three_backends(self) -> None:
        ptx_log = """
ptxas info    : Compiling entry function '_Z10moe_sum_kPf' for 'sm_89'
ptxas info    : Used 40 registers, 0 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads
"""
        pr = extract_native_resource_summary(ptx_log)
        self.assertEqual(pr["backend"], "cuda")
        self.assertEqual(pr["max_regs"], 40)
        self.assertTrue(pr["has_spills"])
        self.assertEqual(pr["total_spill_bytes"], 32)
        # Newer ptxas reports the spills on the line before, and only for the function that the line follows.
        split = extract_native_resource_summary("""
ptxas info    : Compiling entry function 'spills' for 'sm_89'
ptxas info    : Function properties for spills
    16 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 320 bytes cmem[0]
ptxas info    : Compiling entry function 'clean' for 'sm_89'
ptxas info    : Used 16 registers, 0 bytes smem, 320 bytes cmem[0]
""")
        self.assertEqual([k["spill_bytes"] for k in split["kernels"]], [12, 0])

        amd_ir = """
  - .name: muse_hip_k
    .vgpr_count: 88
    .sgpr_count: 36
    .group_segment_fixed_size: 8192
    .private_segment_fixed_size: 0
"""
        ar = extract_native_resource_summary("", ir_text=amd_ir)
        self.assertEqual(ar["backend"], "hip")
        self.assertEqual(ar["max_regs"], 88)
        self.assertEqual(ar["max_smem_bytes"], 8192)
        self.assertFalse(ar["has_spills"])

        # Real ROCm 7.2 .amdgpu_metadata regression: .group_segment_fixed_size before .name + v_wmma_ count + nested .args "- "
        rocm72_ir = """
  v_wmma_f32_16x16x16_bf16 v[0:7], v[8:15], v[16:23], v[0:7]
  v_wmma_f32_16x16x16_bf16 v[24:31], v[8:15], v[32:39], v[24:31]
amdhsa.kernels:
  - .args:
      - .address_space: global
        .offset: 0
    .group_segment_fixed_size: 12932
    .name: muse_hip_v3_wmma_fused
    .private_segment_fixed_size: 0
    .sgpr_count: 57
    .vgpr_count: 151
"""
        r72 = extract_native_resource_summary("", ir_text=rocm72_ir)
        self.assertEqual(r72["backend"], "hip")
        self.assertEqual(len(r72["kernels"]), 1)
        self.assertEqual(r72["kernels"][0]["name"], "muse_hip_v3_wmma_fused")
        self.assertEqual(r72["kernels"][0]["regs"], 151)
        self.assertEqual(r72["kernels"][0]["smem_bytes"], 12932)
        self.assertEqual(r72["mma_inst_count"], 2)

        maca_ir = """
maca info : Used 128 MTregisters, 40 STregisters, 32 KiB WSM, 0 bytes spill stores, 0 bytes spill loads
.text
  __builtin_mxc_load_global_async128(d, s)
  __builtin_mxc_byte_perm(mt1, mt2, st0)
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
  __builtin_mxc_arrive_gvmcnt(0)
"""
        mr = extract_native_resource_summary("", ir_text=maca_ir)
        self.assertEqual(mr["backend"], "maca")
        self.assertEqual(mr["max_regs"], 128)
        self.assertEqual(mr["max_sgprs"], 40)
        self.assertEqual(mr["max_smem_bytes"], 32 * 1024)
        self.assertEqual(mr["mma_inst_count"], 1)
        self.assertEqual(mr["min_gvmcnt_wait_distance"], 3)

    def test_detect_stagnation_on_real_report_bottlenecks(self) -> None:
        muse = detect_triton_stagnation(
            [
                {"speedup": 42.1, "sol_pct": 18.14},
                {"speedup": 42.0, "sol_pct": 18.18},
                {"speedup": 44.7, "sol_pct": 19.34},
            ],
            backend="gfx1100",
        )
        self.assertTrue(muse["escalate_to_native_cpp"])
        self.assertEqual(muse["suggested_backend"], "hip")
        self.assertTrue(muse["policy_patch"]["allow_native_cpp_extension"])

        moe_sum = detect_triton_stagnation(
            [{"speedup": 5.30, "vs_compile": 0.960}, {"speedup": 5.08, "vs_compile": 0.917}],
            backend="sm_89",
        )
        self.assertTrue(moe_sum["escalate_to_native_cpp"])
        self.assertIn("trailing_torch_compile", " ".join(moe_sum["reasons"]))

        healthy = detect_triton_stagnation(
            [
                {"speedup": 10.0, "sol_pct": 82.0, "vs_compile": 1.4},
                {"speedup": 11.2, "sol_pct": 88.0, "vs_compile": 1.6},
            ],
            backend="sm_89",
        )
        self.assertFalse(healthy["escalate_to_native_cpp"])

    def test_strip_eval_secrets(self) -> None:
        clean = strip_eval_secrets({"PATH": "/usr/bin", "OPENAI_API_KEY": "redacted", "MY_TOKEN": "redacted"})
        self.assertIn("PATH", clean)
        self.assertNotIn("OPENAI_API_KEY", clean)
        self.assertNotIn("MY_TOKEN", clean)


if __name__ == "__main__":
    unittest.main()
