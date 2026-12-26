import os
import tempfile
import time
import unittest

from karsi_py_eval import (
    analyze_kineto_chrome_trace,
    check_output_layouts,
    check_raw_outputs_integrity,
    check_reference_locked_dtype,
    check_storage_disjoint,
    classify_oom_exception,
    derive_case_seeds,
    export_lowered_ir_artifacts,
    fast_native_signature,
    format_subkernel_hotspots,
)


class _FakeStorage:
    def __init__(self, ptr: int, nbytes: int):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr

    def nbytes(self) -> int:
        return self._nbytes


class _FakeTensor:
    def __init__(self, ptr: int, nbytes: int, shape=(4, 8), strides=(8, 1), contiguous=True):
        self._storage = _FakeStorage(ptr, nbytes)
        self.shape = shape
        self._strides = strides
        self._contiguous = contiguous

    def untyped_storage(self):
        return self._storage

    def stride(self):
        return self._strides

    def is_contiguous(self):
        return self._contiguous


class TestSharedPyEval(unittest.TestCase):
    def test_seed_slots_disjoint(self):
        slots = derive_case_seeds(20260101, 3)
        self.assertEqual(len(set(slots.values())), 5)

    def test_storage_overlap_and_allowed_alias(self):
        inp = _FakeTensor(0x1000, 256)
        sliced_view = _FakeTensor(0x1040, 128)  # non-zero byte-offset alias inside input storage
        fresh_out = _FakeTensor(0x3000, 256)

        err = check_storage_disjoint(sliced_view, {"x": inp})
        self.assertIsNotNone(err)
        self.assertIn("storage_overlap", err)
        self.assertIsNone(check_storage_disjoint(fresh_out, {"x": inp}))

        # Reference-gated pass-through view exemption (e.g. untouched V slice in QKV+RoPE).
        self.assertIsNotNone(check_raw_outputs_integrity((fresh_out, sliced_view), {"x": inp}))
        self.assertIsNone(
            check_raw_outputs_integrity((fresh_out, sliced_view), {"x": inp}, allowed_alias_indices=(1,))
        )

    def test_output_layout_contracts(self):
        contig = _FakeTensor(0x2000, 128, shape=(4, 8), strides=(8, 1), contiguous=True)
        non_contig = _FakeTensor(0x2000, 128, shape=(4, 8), strides=(16, 1), contiguous=False)
        col_major = _FakeTensor(0x2000, 128, shape=(4, 8), strides=(1, 4), contiguous=False)

        self.assertIsNone(check_output_layouts((contig,), ["contiguous"]))
        self.assertIn("output_layout", check_output_layouts((non_contig,), ["contiguous"]))
        self.assertIsNone(check_output_layouts((col_major,), [{"output_index": 0, "layout": "column_major"}]))
        self.assertIn("output_layout", check_output_layouts((contig,), ["column_major"]))

    def test_reference_locked_dtype_blocks_precision_downgrade(self):
        self.assertIsNone(check_reference_locked_dtype("out", "torch.float32", "torch.float32"))
        self.assertIn("dtype_mismatch", check_reference_locked_dtype("out", "torch.bfloat16", "torch.float32"))
        self.assertIn("dtype_mismatch", check_reference_locked_dtype("out", "torch.int32", "torch.float16"))

    def test_oom_three_side_attribution(self):
        class OutOfMemoryError(RuntimeError):
            pass

        is_oom, tag, _ = classify_oom_exception(OutOfMemoryError("CUDA out of memory"), "reference")
        self.assertTrue(is_oom)
        self.assertEqual(tag, "reference_oom")

        is_oom2, tag2, _ = classify_oom_exception(ValueError("bad shape"), "candidate")
        self.assertFalse(is_oom2)
        self.assertEqual(tag2, "faulted")

    def test_fast_native_signature_invalidates_on_binary_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            cubin = os.path.join(td, "k.cubin")
            with open(cubin, "wb") as f:
                f.write(b"cubin-v1")
            cache = {}
            sig1 = fast_native_signature(td, "fallback", cache)
            self.assertNotEqual(sig1, "fallback")
            time.sleep(0.01)
            with open(cubin, "wb") as f:
                f.write(b"cubin-v2-tampered")
            sig2 = fast_native_signature(td, "fallback", cache)
            self.assertNotEqual(sig1, sig2)

    def test_subkernel_hotspot_formatting_and_ir_export(self):
        hot = format_subkernel_hotspots(
            [("_stage1_qk", 75.0), ("_stage2_reduce", 25.0), ("aten::empty", 0.0)],
            top_k=3,
        )
        self.assertIn("hotspots: _stage1_qk=75.0% (75.0us x1), _stage2_reduce=25.0% (25.0us x1)", hot)

        with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
            sub = os.path.join(src_dir, "triton", "abc")
            os.makedirs(sub, exist_ok=True)
            asm_p = os.path.join(sub, "kern.amdgcn")
            ttgir_p = os.path.join(sub, "kern.ttgir")
            with open(asm_p, "w") as f:
                f.write("; amdgcn kernel\ns_endpgm\n")
            with open(ttgir_p, "w") as f:
                f.write("module {}\n")
            exported = export_lowered_ir_artifacts([src_dir], dst_dir, max_files=2)
            self.assertEqual(len(exported), 2)
            self.assertTrue(os.path.basename(exported[0]).endswith(".amdgcn"))

    def test_kineto_chrome_trace_implicit_glue_and_comm_overlap(self):
        trace = {
            "traceEvents": [
                {"name": "aten::contiguous", "cat": "cpu_op", "ph": "X", "pid": 1, "tid": 1, "ts": 10.0, "dur": 20.0},
                {"name": "cudaMemcpyAsync", "cat": "cuda_runtime", "ph": "X", "pid": 1, "tid": 1, "ts": 12.0, "dur": 5.0, "args": {"correlation": 42}},
                {"name": "cudaLaunchKernel", "cat": "cuda_runtime", "ph": "X", "pid": 1, "tid": 1, "ts": 35.0, "dur": 4.0, "args": {"correlation": 43}},
                {"name": "main_compute_kernel", "cat": "kernel", "ph": "X", "pid": 2, "tid": 7, "ts": 40.0, "dur": 80.0, "args": {"correlation": 43}},
                {"name": "Memcpy DtoD (Device -> Device)", "cat": "gpu_memcpy", "ph": "X", "pid": 2, "tid": 7, "ts": 20.0, "dur": 20.0, "args": {"correlation": 42}},
                {"name": "ncclAllReduce", "cat": "kernel", "ph": "X", "pid": 2, "tid": 8, "ts": 60.0, "dur": 40.0, "args": {"correlation": 44}},
            ]
        }
        rep = analyze_kineto_chrome_trace(trace, top_k=3)
        self.assertIn("main_compute_kernel", rep["summary"])
        self.assertIn("implicit_glue:", rep["summary"])
        self.assertIn("aten::contiguous", rep["summary"])
        self.assertIn("comm_overlap:", rep["summary"])
        self.assertAlmostEqual(rep["implicit_glue_pct"], 20.0 / 140.0 * 100.0, places=1)
        self.assertAlmostEqual(rep["comm_overlap_pct"], 40.0 / 100.0 * 100.0, places=1)


if __name__ == "__main__":
    unittest.main()
