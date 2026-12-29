import os
import tempfile
import time
import unittest

from karsi_py_eval import (
    analyze_kineto_chrome_trace,
    build_extreme_ragged_seqlens,
    build_skewed_sparse_indices,
    build_zipfian_gating_logits,
    build_zipfian_topk_ids,
    check_graph_capture,
    check_output_layouts,
    check_raw_outputs_integrity,
    check_reference_locked_dtype,
    check_storage_disjoint,
    classify_oom_exception,
    derive_case_seeds,
    evaluate_skew_degradation,
    export_lowered_ir_artifacts,
    fast_native_signature,
    format_subkernel_hotspots,
    sample_zipfian_probabilities,
    summarize_routing_skew,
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

    def test_check_graph_capture_mock_pass_sync_fail_and_mutated_replay(self):
        class _FakeGraphTensor:
            def __init__(self, values, ptr=0x4000, dtype="torch.float32", is_float=True):
                self.values = list(values)
                self._ptr = ptr
                self.dtype = dtype
                self.shape = (len(self.values),)
                self._is_float = is_float
                self.device = "cuda:0"
                self._storage = _FakeStorage(ptr, max(1, len(self.values) * 4))

            def untyped_storage(self):
                return self._storage

            def stride(self):
                return (1,)

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return self._ptr

            def numel(self):
                return len(self.values)

            def is_floating_point(self):
                return self._is_float

            def detach(self):
                return self

            def clone(self):
                return _FakeGraphTensor(self.values, ptr=self._ptr + 0x100000 + id(self) % 0x1000, dtype=self.dtype, is_float=self._is_float)

            def copy_(self, other):
                self.values[:] = other.values[:]
                return self

            def fill_(self, val):
                self.values = [val] * len(self.values)
                return self

            def to(self, device=None):
                return self

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        class _FakeStream:
            def wait_stream(self, _other):
                pass

            def synchronize(self):
                pass

        class _FakeStreamCtx:
            def __init__(self, _s):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeGraph:
            def __init__(self):
                self.fn = None

            def replay(self):
                if self.fn is not None:
                    self.fn()

        class _FakeGraphCtx:
            def __init__(self, cuda_obj, g, stream=None):
                self.cuda_obj = cuda_obj
                self.g = g

            def __enter__(self):
                self.cuda_obj._cur_graph = self.g
                return self.g

            def __exit__(self, *args):
                self.cuda_obj._cur_graph = None
                return False

        class _FakeCuda:
            def __init__(self):
                self._cur_graph = None

            def is_available(self):
                return True

            def Stream(self):
                return _FakeStream()

            def current_stream(self):
                return _FakeStream()

            def stream(self, s):
                return _FakeStreamCtx(s)

            def synchronize(self):
                pass

            def CUDAGraph(self):
                return _FakeGraph()

            def graph(self, g, stream=None):
                return _FakeGraphCtx(self, g, stream=stream)

        class _FakeTorch:
            bool = "torch.bool"
            cuda = _FakeCuda()

            @staticmethod
            def is_tensor(obj):
                return isinstance(obj, _FakeGraphTensor)

            @staticmethod
            def no_grad():
                return _NoGrad()

        ft = _FakeTorch()
        def _cmp(label, got, want):
            return None if got.values == want.values else f"{label}: mismatch {got.values} != {want.values}"

        # 1. Valid graph-capturable kernel captures & replays mutated input B identically.
        captured_box = {}
        def _good_fn(x):
            out = _FakeGraphTensor([v * 2.0 for v in x.values], ptr=0x9000)
            def _replay():
                out.values[:] = [v * 2.0 for v in x.values]
            # Simulate real CUDA graph re-executing kernel on static buffer `x` -> `out`.
            ft.cuda._cur_graph.fn = _replay
            captured_box["out"] = out
            return out

        inp_a = {"x": _FakeGraphTensor([1.0, 2.0, 3.0], ptr=0x1000)}
        inp_b = {"x": _FakeGraphTensor([4.0, -5.0, 6.0], ptr=0x2000)}
        # On replay test, capture updates static_inputs["x"] in-place; make good_fn read static buf directly.
        def _capture_safe_fn(x):
            out = _FakeGraphTensor([v * 2.0 for v in x.values], ptr=0x9000)
            if ft.cuda._cur_graph is not None:
                ft.cuda._cur_graph.fn = lambda: out.values.__setitem__(slice(None), [v * 2.0 for v in x.values])
            return out

        ok, err, meta = check_graph_capture(_capture_safe_fn, inp_a, compare_fn=_cmp, mutate_inputs=inp_b, torch_mod=ft)
        self.assertTrue(ok, err)
        self.assertIsNone(err)
        self.assertTrue(meta["mutated_replay_verified"])
        self.assertEqual(meta["replays"], 2)

        # 2. Sync violation during capture fails closed.
        calls = {"n": 0}
        def _sync_bad_fn(x):
            calls["n"] += 1
            if calls["n"] >= 4:
                raise RuntimeError("cudaErrorStreamCaptureUnsupported: .item() sync during capture")
            return _FakeGraphTensor([v for v in x.values], ptr=0x9100)

        ok2, err2, meta2 = check_graph_capture(_sync_bad_fn, inp_a, compare_fn=_cmp, mutate_inputs=inp_b, torch_mod=ft)
        self.assertFalse(ok2)
        self.assertTrue(meta2["sync_violation"])
        self.assertIn("graph_capture:", err2)

        # 3. Stale output (ignores mutated input on replay) fails replay_B_mutated.
        def _stale_fn(x):
            frozen = list(x.values)
            out = _FakeGraphTensor([v * 2.0 for v in frozen], ptr=0x9200)
            if ft.cuda._cur_graph is not None:
                ft.cuda._cur_graph.fn = lambda: out.values.__setitem__(slice(None), [v * 2.0 for v in frozen])
            return out

        ok3, err3, _ = check_graph_capture(_stale_fn, inp_a, compare_fn=_cmp, mutate_inputs=inp_b, torch_mod=ft)
        self.assertFalse(ok3)
        self.assertIn("replay_B_mutated", err3)

        # 4. N44: empty mutate_inputs={}, identical values, or shape/dtype mismatch fallback must NOT set mutated_replay_verified=True.
        ok_empty, err_empty, meta_empty = check_graph_capture(_capture_safe_fn, inp_a, compare_fn=_cmp, mutate_inputs={}, torch_mod=ft)
        self.assertTrue(ok_empty, err_empty)
        self.assertFalse(meta_empty["mutated_replay_verified"])

        same_b = {"x": _FakeGraphTensor([1.0, 2.0, 3.0], ptr=0x2100)}
        ok_same, err_same, meta_same = check_graph_capture(_capture_safe_fn, inp_a, compare_fn=_cmp, mutate_inputs=same_b, torch_mod=ft)
        self.assertTrue(ok_same, err_same)
        self.assertFalse(meta_same["mutated_replay_verified"])

        bad_shape_b = {"x": _FakeGraphTensor([9.0, 9.0], ptr=0x2200)}
        ok_shape, err_shape, meta_shape = check_graph_capture(_capture_safe_fn, inp_a, compare_fn=_cmp, mutate_inputs=bad_shape_b, torch_mod=ft)
        self.assertTrue(ok_shape, err_shape)
        self.assertFalse(meta_shape["mutated_replay_verified"])

        bad_dtype_b = {"x": _FakeGraphTensor([9.0, 9.0, 9.0], ptr=0x2300, dtype="torch.float16")}
        ok_dt, err_dt, meta_dt = check_graph_capture(_capture_safe_fn, inp_a, compare_fn=_cmp, mutate_inputs=bad_dtype_b, torch_mod=ft)
        self.assertTrue(ok_dt, err_dt)
        self.assertFalse(meta_dt["mutated_replay_verified"])

    def test_zipfian_skew_ragged_seqlens_and_sparse_indices(self):
        probs = sample_zipfian_probabilities(16, alpha=1.25)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertGreater(probs[0], probs[-1] * 10.0)

        topk_ids = build_zipfian_topk_ids(512, 256, 8, alpha=1.35, seed=42, empty_expert_fraction=0.25)
        self.assertEqual(len(topk_ids), 512)
        self.assertTrue(all(len(set(row)) == 8 for row in topk_ids))
        skew = summarize_routing_skew(topk_ids, 256)
        self.assertGreaterEqual(skew["empty_experts"], 64)
        self.assertGreater(skew["imbalance_ratio"], 5.0)

        logits = build_zipfian_gating_logits(32, 64, 4, alpha=1.3, seed=7, empty_expert_fraction=0.25)
        self.assertEqual(len(logits), 32)
        self.assertEqual(len(logits[0]), 64)
        # Verify at least 16 experts are strongly suppressed to empty (< -15.0).
        empty_cols = [e for e in range(64) if all(row[e] < -15.0 for row in logits)]
        self.assertGreaterEqual(len(empty_cols), 16)

        ragged = build_extreme_ragged_seqlens(16, 4096, seed=9, include_empty=True, hot_share=0.75)
        self.assertEqual(len(ragged), 16)
        self.assertLessEqual(sum(ragged), 4096)
        self.assertGreater(max(ragged), 2500)
        self.assertIn(0, ragged)
        self.assertGreater(ragged[-1], 0)

        sparse = build_skewed_sparse_indices(8, 256, 32, page_size=64, alpha=1.3, empty_token_rows=1, empty_block_prob=0.5, block_n=64, seed=11)
        self.assertEqual(len(sparse), 8)
        self.assertEqual(len(sparse[0]), 256)
        self.assertEqual(sparse[0].count(-1), 255)
        # Confirm hot-block -1 skipping exists in later rows.
        self.assertTrue(any(-1 in row for row in sparse[1:]))

        deg = evaluate_skew_degradation(100.0, 73.5, 100.0, 100.0)
        self.assertTrue(deg["uniform_overfit"])
        deg_ok = evaluate_skew_degradation(100.0, 65.0, 100.0, 68.0)
        self.assertFalse(deg_ok["uniform_overfit"])


if __name__ == "__main__":
    unittest.main()
