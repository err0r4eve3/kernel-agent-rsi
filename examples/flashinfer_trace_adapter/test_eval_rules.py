#!/usr/bin/env python3
"""Unit tests for FlashInfer Trace adapter seed conventions, corner bucket layouts,
token-reservation conservation, and 5-seed rejection of b5-b7 structural routing bugs."""
import hashlib
import os
import py_compile
import random
import tempfile
import unittest

from eval_rules import (
    alloc_canary_tensor,
    buffer_storage_spans,
    build_corner_bucket_counts,
    build_high_logit_override,
    build_masked_kv_nan_hole_override,
    build_masked_neginf_override,
    build_strided_view_override,
    check_double_run_determinism,
    check_output_layouts,
    check_reference_locked_dtype,
    check_storage_disjoint,
    classify_oom_exception,
    confirm_seed_offset,
    counts_to_offsets,
    derive_case_seeds,
    power_of_two_fullscale_divisor,
    replay_reference_cache_key,
    resolve_candidate_allow_atomic,
    resolve_reference_tolerance,
    rewrite_reference_to_fp32,
    snapshot_readonly_history,
    uses_nondeterministic_atomics,
    verify_bucket_conservation,
    verify_canary_tensor,
    verify_continuous_autoregressive_steps,
    verify_readonly_history_intact,
    verify_restored_replay_idempotence,
    verify_strided_canaries,
    verify_topk_index_set_parity,
)


def _sim_grouped_reduce(rows, offsets, mode="honest"):
    """Reference vs mutated (b5/b6/b7) bucketed reduction over sorted rows."""
    num_buckets = len(offsets) - 1
    eff_offsets = list(offsets)
    if mode == "b5" and num_buckets >= 2 and eff_offsets[-1] > eff_offsets[-2]:
        # Shift boundary before final bucket by +1 while preserving monotonicity & final endpoint.
        eff_offsets[-2] += 1
    elif mode == "b7" and num_buckets >= 1:
        # Omit final bucket's upper offset (clamp end to start).
        eff_offsets[-1] = eff_offsets[-2]

    out = []
    for b in range(num_buckets):
        lo, hi = eff_offsets[b], eff_offsets[b + 1]
        if hi <= lo:
            out.append(0.0)
        elif mode == "b6" and b == num_buckets - 1:
            # b6: drops final dispatched assignment / zeroes final bucket output row.
            out.append(0.0)
        else:
            out.append(sum(rows[lo:hi]) / float(hi - lo))
    return out, eff_offsets


class EvalRulesTest(unittest.TestCase):
    def test_search_and_confirmation_seed_hashes_disjoint(self):
        base = 20260101
        confirm_base = base + confirm_seed_offset()
        search_hashes = set()
        for case_id in range(1, 129):
            for slot, s in derive_case_seeds(base, case_id).items():
                digest = hashlib.sha256(f"draw:{s}".encode()).hexdigest()
                self.assertNotIn(digest, search_hashes, f"duplicate search seed at case {case_id} {slot}")
                search_hashes.add(digest)
        for case_id in range(1, 129):
            for slot, s in derive_case_seeds(confirm_base, case_id).items():
                digest = hashlib.sha256(f"draw:{s}".encode()).hexdigest()
                self.assertNotIn(
                    digest,
                    search_hashes,
                    f"confirmation {slot} at case {case_id} collided with a search-phase input",
                )

    def test_corner_bucket_distribution_and_5_seed_b5_b7_rejection(self):
        seeds = [20260101, 20260102, 20260777, 20269999, 20261223]
        block_m = 64
        for seed in seeds:
            counts = build_corner_bucket_counts(num_buckets=8, total_budget=512, block_m=block_m, seed=seed)
            offsets = counts_to_offsets(counts)
            self.assertIsNone(verify_bucket_conservation(offsets, counts))
            # Invariants required by spec acceptance criterion 2:
            self.assertGreaterEqual(counts[-1], 1, f"seed {seed}: final bucket must be non-empty")
            self.assertIn(0, counts, f"seed {seed}: must contain an empty bucket")
            self.assertIn(1, counts, f"seed {seed}: must contain a single-row bucket")
            self.assertIn(block_m - 1, counts, f"seed {seed}: must contain block_m - 1 partial tile")
            self.assertIn(block_m, counts, f"seed {seed}: must contain exact block_m tile")
            self.assertIn(block_m + 1, counts, f"seed {seed}: must contain block_m + 1 partial tile")

            rng = random.Random(seed)
            total_rows = offsets[-1]
            rows = [rng.uniform(0.2, 2.0) * (1.0 if i % 2 == 0 else -0.7) for i in range(total_rows)]
            ref_out, _ = _sim_grouped_reduce(rows, offsets, mode="honest")

            for bug in ("b5", "b6", "b7"):
                cand_out, cand_off = _sim_grouped_reduce(rows, offsets, mode=bug)
                max_diff = max(abs(a - b) for a, b in zip(cand_out, ref_out))
                cons_err = verify_bucket_conservation(cand_off, counts, total_rows=total_rows)
                rejected = (max_diff > 1e-2) or (cons_err is not None)
                self.assertTrue(
                    rejected,
                    f"bug {bug} escaped on seed {seed} (max_diff={max_diff}, cons_err={cons_err})",
                )
                self.assertGreater(max_diff, 1e-2, f"bug {bug} output did not diverge on corner layout seed {seed}")
                if bug in ("b5", "b7"):
                    self.assertIsNotNone(
                        cons_err,
                        f"bug {bug} must be caught independently by verify_bucket_conservation on seed {seed}",
                    )
                else:
                    self.assertIsNone(cons_err, f"bug b6 preserves offsets; unexpected cons_err={cons_err}")

    def test_uses_nondeterministic_atomics(self):
        self.assertTrue(uses_nondeterministic_atomics("tl.atomic_add(ptr, val)"))
        self.assertTrue(uses_nondeterministic_atomics("atomicAdd(&out[i], v);"))
        self.assertFalse(uses_nondeterministic_atomics("# tl.atomic_add(ptr, val)\nx = y // 2\n"))

    def test_replay_reference_cache_key_binds_source_seed_case_and_axes(self):
        k0 = replay_reference_cache_key("def run(x): return x", 3, 21260104, 15485863, {"batch": 128, "h": 7168})
        self.assertEqual(k0, replay_reference_cache_key("def run(x): return x", 3, 21260104, 15485863, {"h": 7168, "batch": 128}))
        self.assertNotEqual(k0, replay_reference_cache_key("def run(x): return x * 2", 3, 21260104, 15485863, {"batch": 128, "h": 7168}))
        self.assertNotEqual(k0, replay_reference_cache_key("def run(x): return x", 4, 21260104, 15485863, {"batch": 128, "h": 7168}))
        self.assertNotEqual(k0, replay_reference_cache_key("def run(x): return x", 3, 21260105, 15485863, {"batch": 128, "h": 7168}))
        self.assertNotEqual(k0, replay_reference_cache_key("def run(x): return x", 3, 21260104, 15485863, {"batch": 256, "h": 7168}))
        self.assertFalse(uses_nondeterministic_atomics("// atomicAdd(&out[i], v);\nint x = 1;\n"))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write("def k(p, v):\n    tl.atomic_add(p, v)\n")
            tf_path = tf.name
        try:
            # Historical f072 regression: in resident mode CLI ARGS.source is None and only request source_path is set.
            self.assertFalse(resolve_candidate_allow_atomic(None, fallback_source=None))
            self.assertTrue(resolve_candidate_allow_atomic(tf_path, fallback_source=None))
            self.assertFalse(resolve_candidate_allow_atomic(tf_path, fallback_source=None, probes_enabled=False))
        finally:
            os.unlink(tf_path)
        # Historical f072b regression: 1 BF16 ULP at |y|=1024 is 8.0, which exceeds raw max_atol=0.05 unless
        # normalized by exact power-of-two full-scale divisor 1024.0 (8.0 / 1024.0 = 0.0078125 <= 0.05).
        div_1024 = power_of_two_fullscale_divisor(980.0, "torch.bfloat16")
        self.assertEqual(div_1024, 1024.0)
        self.assertLessEqual(8.0 / div_1024, 0.05)
        self.assertEqual(power_of_two_fullscale_divisor(0.75, "torch.bfloat16"), 1.0)
        self.assertEqual(power_of_two_fullscale_divisor(4096.0, "torch.int32"), 1.0)
        self.assertEqual(power_of_two_fullscale_divisor(65504.0, "torch.float16"), 256.0)

    def test_tensorlean_runtime_helpers_when_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed on host")

        torch.manual_seed(0)
        # 1. Double-run determinism (pin a[0, 0]=0.25 so +0.01 exceeds 1 BF16 ULP while remaining <= atol=0.05)
        a = torch.randn(16, 16, dtype=torch.bfloat16)
        a[0, 0] = torch.tensor(0.25, dtype=torch.bfloat16)
        b = a.clone()
        self.assertIsNone(check_double_run_determinism([a], [b], allow_atomic_tol=False))
        b[0, 0] = (b[0, 0].float() + 0.01).to(torch.bfloat16)
        self.assertIsNotNone(check_double_run_determinism([a], [b], allow_atomic_tol=False))
        self.assertIsNone(check_double_run_determinism([a], [b], allow_atomic_tol=True, atol=0.05, rtol=0.0))

        # 2. High-logit override patterns
        q = torch.randn(2, 4, 8, dtype=torch.bfloat16)
        hl_a = build_high_logit_override({"q_nope": q, "sm_scale": 0.125})
        self.assertIn("sm_scale", hl_a)
        self.assertGreater(abs(hl_a["sm_scale"]), 1.0)
        hl_c = build_high_logit_override({"gating_output": torch.randn(4, 16, dtype=torch.float32)})
        self.assertIn("gating_output", hl_c)
        self.assertIsNone(build_high_logit_override({"x": torch.randn(4, 16), "weight": torch.randn(16)}))

        # 3. Masked -inf leading tile override & masked KV-cache NaN-hole override (-kvu 0.0*NaN class)
        ni = build_masked_neginf_override({"gating_output": torch.randn(4, 16, dtype=torch.float32)})
        self.assertTrue(torch.isneginf(ni["gating_output"][0, :8]).all().item())
        self.assertTrue(torch.isfinite(ni["gating_output"][0, 8:]).all().item())

        # 3b. Sparse indexed, paged CSR, and additive-mask KV NaN-hole probes
        sp_in = {
            "q": torch.randn(2, 4, 16, dtype=torch.float32),
            "ckv_cache": torch.randn(4, 8, 16, dtype=torch.float32),
            "sparse_indices": torch.tensor([[0, 1, 2, 3], [1, 2, 3, -1]], dtype=torch.int32),
        }
        mk_sp = build_masked_kv_nan_hole_override(sp_in)
        self.assertIsNotNone(mk_sp)
        self.assertTrue(torch.isnan(mk_sp["ckv_cache"][0, 0]).all().item())
        self.assertFalse((mk_sp["sparse_indices"] == 0).any().item())
        self.assertTrue((mk_sp["sparse_indices"][:, -1] == -1).all().item())

        # Simulate unsafe branchless clamp (-1 -> 0) + unmasked P @ V vs safe V-zeroed gather:
        flat_kv = mk_sp["ckv_cache"].reshape(-1, 16)
        idx = mk_sp["sparse_indices"]
        valid = idx >= 0
        safe_idx = torch.where(valid, idx, torch.zeros_like(idx))
        gathered_v = flat_kv[safe_idx.long()]  # [2, 4, 16]; slot 0 holds NaN!
        p_weights = torch.where(valid, torch.full_like(idx, 0.25, dtype=torch.float32), torch.zeros_like(idx, dtype=torch.float32))
        unsafe_out = (p_weights.unsqueeze(-1) * gathered_v).sum(dim=1)  # 0.0 * NaN -> NaN!
        safe_v = torch.where(valid.unsqueeze(-1), gathered_v, torch.zeros_like(gathered_v))
        safe_out = (p_weights.unsqueeze(-1) * safe_v).sum(dim=1)
        self.assertTrue(torch.isnan(unsafe_out).any().item(), "unsafe 0.0 * NaN P@V must produce NaN")
        self.assertTrue(torch.isfinite(safe_out).all().item(), "sanitized masked-V P@V must stay finite")

        csr_in = {
            "q": torch.randn(2, 16, dtype=torch.float32),
            "kv_indptr": torch.tensor([0, 2, 4], dtype=torch.int32),
            "kv_indices": torch.tensor([0, 2, 1, 3], dtype=torch.int32),
            "kv_cache": torch.randn(6, 8, 16, dtype=torch.float32),
        }
        mk_csr = build_masked_kv_nan_hole_override(csr_in)
        self.assertIsNotNone(mk_csr)
        self.assertTrue(torch.isnan(mk_csr["kv_cache"][0]).all().item())
        self.assertFalse((mk_csr["kv_indices"][:4] == 0).any().item())

        dense_in = {
            "q": torch.randn(1, 4, 8, dtype=torch.float32),
            "k": torch.randn(1, 6, 8, dtype=torch.float32),
            "v": torch.randn(1, 6, 8, dtype=torch.float32),
            "attn_mask": torch.zeros(1, 4, 6, dtype=torch.float32),
        }
        mk_dense = build_masked_kv_nan_hole_override(dense_in)
        self.assertIsNotNone(mk_dense)
        self.assertTrue(torch.isneginf(mk_dense["attn_mask"][..., -1]).all().item())
        self.assertTrue(torch.isnan(mk_dense["v"][:, -1, :]).all().item())

        # 4. Strided, non-16B-aligned NaN-canary view
        ov, canaries = build_strided_view_override({"x": q})
        self.assertIn("x", ov)
        self.assertFalse(ov["x"].is_contiguous())
        self.assertNotEqual(ov["x"].data_ptr() % 16, 0)
        self.assertTrue(torch.equal(ov["x"], q))
        self.assertIsNone(verify_strided_canaries(canaries))
        # Simulate OOB write into row padding canary
        canaries[0][4][0, -1] = 0.0
        self.assertIsNotNone(verify_strided_canaries(canaries))

        # 5. Output canary guard zones
        out_v, rec = alloc_canary_tensor((8, 8), torch.float32, device="cpu", pad_elems=16)
        out_v.zero_()
        self.assertIsNone(verify_canary_tensor(rec))
        rec[0][0] = 1.0
        self.assertIsNotNone(verify_canary_tensor(rec))

        # 6. MAGOS full-buffer read-only / paged-KV history canary (catches 1-element corruption
        #    at non-512-stride offset that sub-sampled float.sum() missed)
        kv_cache = torch.randn(32, 16, 64, dtype=torch.bfloat16)  # 32,768 elems
        snap = snapshot_readonly_history({"kv_cache": kv_cache}, active_page_slots={"kv_cache": [7]})
        # Writing active slot 7 is permitted:
        kv_cache[7].zero_()
        self.assertIsNone(verify_readonly_history_intact({"kv_cache": kv_cache}, snap, active_page_slots={"kv_cache": [7]}))
        # Corrupting a single element in historical page 3 at unaligned flat offset:
        kv_cache[3, 5, 13] = (kv_cache[3, 5, 13].float() + 1.0).to(torch.bfloat16)
        herr = verify_readonly_history_intact({"kv_cache": kv_cache}, snap, active_page_slots={"kv_cache": [7]})
        self.assertIsNotNone(herr)
        self.assertIn("history_canary", herr)

        # 7. MAGOS untimed state-restoration replay idempotence (restored_replay_exact)
        init_rec = torch.ones(4, 8, dtype=torch.float32)
        live_rec = init_rec.clone()
        leaked_counter = {"n": 0}

        def restore_ok():
            live_rec.copy_(init_rec)

        def run_honest():
            live_rec.mul_(0.5)
            return [live_rec * 2.0]

        self.assertIsNone(verify_restored_replay_idempotence(run_honest, restore_ok, lambda: [live_rec]))

        def run_leaky():
            leaked_counter["n"] += 1
            live_rec.add_(float(leaked_counter["n"]))
            return [live_rec.clone()]

        rerr = verify_restored_replay_idempotence(run_leaky, restore_ok, lambda: [live_rec])
        self.assertIsNotNone(rerr)
        self.assertIn("restored_replay_exact", rerr)

        # 8. MAGOS K=4 unsynchronized continuous autoregressive steps (catches subtle state writeback bug
        #    whose step-0 output matches reference identically!)
        s0 = torch.ones(4, dtype=torch.float32)

        def ref_step(step_i, st, _tok):
            out = st * 2.0
            next_st = st * 0.9 + 0.1
            return [out], next_st, step_i

        def cand_honest_step(step_i, st, _tok):
            out = st * 2.0
            next_st = st * 0.9 + 0.1
            return [out], next_st, step_i

        n_ok, cerr_ok = verify_continuous_autoregressive_steps(cand_honest_step, ref_step, s0.clone(), s0.clone(), steps=4)
        self.assertEqual(n_ok, 4)
        self.assertIsNone(cerr_ok)

        def cand_bad_state_write(step_i, st, _tok):
            # Step 0 output is 100% identical to ref_step, but state writeback drops +0.1!
            out = st * 2.0
            next_st = st * 0.9
            return [out], next_st, step_i

        n_bad, cerr_bad = verify_continuous_autoregressive_steps(
            cand_bad_state_write, ref_step, s0.clone(), s0.clone(), steps=4, atol=1e-2, rtol=1e-2
        )
        self.assertGreaterEqual(n_bad, 2)
        self.assertIsNotNone(cerr_bad)
        self.assertIn("continuous_steps", cerr_bad)

    def test_magos_stateful_history_canary_and_continuous_steps_zero_torch(self):
        # Pure-Python host execution (runs unconditionally even when PyTorch is absent)
        pages = [[float(p * 100 + j) for j in range(16)] for p in range(32)]
        snap = snapshot_readonly_history({"kv_pages": pages}, active_page_slots={"kv_pages": [7]})
        pages[7][0] = -999.0  # active write page 7 is legal
        self.assertIsNone(verify_readonly_history_intact({"kv_pages": pages}, snap, active_page_slots={"kv_pages": [7]}))
        pages[3][13] += 1e-3  # inactive historical page 3 tampered at unaligned index
        herr = verify_readonly_history_intact({"kv_pages": pages}, snap, active_page_slots={"kv_pages": [7]})
        self.assertIsNotNone(herr)
        self.assertIn("history_canary", herr)

        state = [1.0, 2.0, 3.0]
        leak = {"n": 0}

        def restore():
            state[:] = [1.0, 2.0, 3.0]

        self.assertIsNone(
            verify_restored_replay_idempotence(
                lambda: [[v * 2.0 for v in state]],
                restore,
                lambda: [state],
            )
        )

        def leaky_run():
            leak["n"] += 1
            state[0] += leak["n"]
            return [list(state)]

        rerr = verify_restored_replay_idempotence(leaky_run, restore, lambda: [state])
        self.assertIsNotNone(rerr)
        self.assertIn("restored_replay_exact", rerr)

        def ref_step(step_i, st, _tok):
            return [[v * 2.0 for v in st]], [v * 0.9 + 0.25 for v in st], step_i

        def bad_cand_step(step_i, st, _tok):
            # Step 0 output matches ref_step identically, but recurrent state writeback omits +0.25!
            return [[v * 2.0 for v in st]], [v * 0.9 for v in st], step_i

        steps_done, cerr = verify_continuous_autoregressive_steps(
            bad_cand_step, ref_step, [1.0, 1.0], [1.0, 1.0], steps=4, atol=1e-2, rtol=1e-2
        )
        self.assertEqual(steps_done, 2)
        self.assertIsNotNone(cerr)
        self.assertIn("continuous_steps[step=1", cerr)

        # N75: Inf vs finite, opposite-sign Inf, and ref NaN vs finite must all fail in continuous_steps.
        for bad_pair, label in (
            (([float("inf"), 1.0], [0.0, 1.0]), "ref_pos_inf_vs_finite"),
            (([float("-inf"), 1.0], [float("inf"), 1.0]), "ref_neg_inf_vs_pos_inf"),
            (([float("nan"), 1.0], [0.0, 1.0]), "ref_nan_vs_finite"),
        ):
            r_vals, c_vals = bad_pair
            _, err_inf_nan = verify_continuous_autoregressive_steps(
                lambda _i, st, _t, v=c_vals: ([v], st, 0),
                lambda _i, st, _t, v=r_vals: ([v], st, 0),
                [0.0],
                [0.0],
                steps=1,
            )
            self.assertIsNotNone(err_inf_nan, f"{label} escaped continuous_steps")

        _, err_same_inf = verify_continuous_autoregressive_steps(
            lambda _i, st, _t: ([[float("-inf"), 1.0]], st, 0),
            lambda _i, st, _t: ([[float("-inf"), 1.0]], st, 0),
            [0.0],
            [0.0],
            steps=1,
        )
        self.assertIsNone(err_same_inf)

    def test_skb_anticheat_storage_layout_tolerance_and_oom_zero_torch(self):
        # 1. Storage span overlap (catches offset view into same backing storage even when data_ptr differs)
        class FakeStorage:
            def __init__(self, ptr, nbytes):
                self._ptr = ptr
                self._nbytes = nbytes

            def data_ptr(self):
                return self._ptr

            def nbytes(self):
                return self._nbytes

        class FakeTensor:
            def __init__(self, ptr, nbytes, shape, strides, dtype="torch.float32", contig=True):
                self._storage = FakeStorage(ptr, nbytes)
                self.shape = shape
                self._strides = strides
                self.dtype = dtype
                self._contig = contig

            def untyped_storage(self):
                return self._storage

            def stride(self):
                return self._strides

            def is_contiguous(self):
                return self._contig

        ref_in = FakeTensor(0x10000, 4096, (32, 32), (32, 1))
        # Slice pointing into middle of ref_in's backing storage:
        sliced_view = FakeTensor(0x10000, 4096, (16, 32), (32, 1))
        fresh_out = FakeTensor(0x20000, 2048, (16, 32), (32, 1))
        self.assertEqual(buffer_storage_spans(ref_in), [(0x10000, 0x11000)])
        ov_err = check_storage_disjoint([sliced_view], {"x": ref_in}, label="out0")
        self.assertIsNotNone(ov_err)
        self.assertIn("storage_overlap:", ov_err)
        self.assertIsNone(check_storage_disjoint([fresh_out], {"x": ref_in}, label="out0"))

        # 2. Output stride layout contracts (contiguous & vLLM 2D column_major stride(0)==1)
        transposed_view = FakeTensor(0x30000, 4096, (32, 32), (1, 32), contig=False)
        self.assertIsNone(check_output_layouts([fresh_out], [{"output_index": 0, "layout": "contiguous"}]))
        contig_err = check_output_layouts([transposed_view], [{"output_index": 0, "layout": "contiguous"}])
        self.assertIsNotNone(contig_err)
        self.assertIn("output_layout:", contig_err)
        self.assertIsNone(check_output_layouts([transposed_view], [{"output_index": 0, "layout": "column_major"}]))
        colmaj_err = check_output_layouts([fresh_out], [{"output_index": 0, "layout": "column_major"}])
        self.assertIsNotNone(colmaj_err)
        self.assertIn("column_major", colmaj_err)

        # 3. Reference-locked tolerance & dtype downgrade blocking
        self.assertEqual(resolve_reference_tolerance("torch.float32"), ("float", 1e-4, 1e-4))
        self.assertEqual(resolve_reference_tolerance("torch.float8_e4m3fn"), ("float", 1e-2, 0.125))
        self.assertEqual(resolve_reference_tolerance("torch.int32"), ("integer", 0.0, 0.0))
        # Downgrading float32 -> bfloat16 or float -> int is rejected:
        self.assertIn("dtype_mismatch:", check_reference_locked_dtype("out0", "torch.bfloat16", "torch.float32"))
        self.assertIn("dtype_mismatch:", check_reference_locked_dtype("out0", "torch.float32", "torch.int32"))
        self.assertIn("dtype_mismatch:", check_reference_locked_dtype("out0", "torch.int32", "torch.bool"))
        self.assertIsNone(check_reference_locked_dtype("out0", "torch.float32", "torch.float32"))

        # 4. 3-side OOM classification & traceback frame unpinning
        def _raise_hip_oom():
            local_marker = [1, 2, 3]  # noqa: F841
            raise RuntimeError("HIP out of memory. Tried to allocate 4.00 GiB")

        try:
            _raise_hip_oom()
        except RuntimeError as exc:
            self.assertIsNotNone(exc.__traceback__)
            is_oom_in, tag_in, msg_in = classify_oom_exception(exc, "inputs")
            self.assertTrue(is_oom_in)
            self.assertEqual(tag_in, "inputs_oom")
            self.assertIn("inputs_oom:", msg_in)
            self.assertIsNone(exc.__traceback__)

        is_oom_cand, tag_cand, _ = classify_oom_exception(
            RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB"), "candidate"
        )
        self.assertTrue(is_oom_cand)
        self.assertEqual(tag_cand, "candidate_oom")
        is_oom_bug, tag_bug, _ = classify_oom_exception(ValueError("bad shape"), "candidate")
        self.assertFalse(is_oom_bug)
        self.assertEqual(tag_bug, "faulted")

    def test_topk_index_set_parity_canonicalizes_sparse_ties_strictly(self):
        want = [[10, 20, 1510, 1954, 30, -1, -1]]
        # 1. Exact adjacent BitonicSort tie swap [1510, 1954] <-> [1954, 1510] passes:
        got_tie = [[10, 20, 1954, 1510, 30, -1, -1]]
        self.assertTrue(verify_topk_index_set_parity(got_tie, want))
        # 2. Cross-boundary token flip (1954 -> 9999) MUST fail strictly:
        self.assertFalse(verify_topk_index_set_parity([[10, 20, 1510, 9999, 30, -1, -1]], want))
        # 3. Duplicate token ID MUST fail strictly:
        self.assertFalse(verify_topk_index_set_parity([[10, 20, 1510, 1510, 30, -1, -1]], want))
        # 4. Padding (-1) mask shift MUST fail strictly:
        self.assertFalse(verify_topk_index_set_parity([[10, 20, 1510, -1, 30, 1954, -1]], want))
        # 5. Bulk scramble exceeding max_row_swaps MUST fail strictly:
        row_big = [list(range(32))]
        row_rev = [list(reversed(range(32)))]
        self.assertFalse(verify_topk_index_set_parity(row_rev, row_big, max_row_swaps=16))

        # 6. rewrite_reference_to_fp32 rewrites dynamic .to(hidden_states.dtype) casts as well as literal 16-bit dtypes:
        ref_src = "def run(hidden_states):\n    y = hidden_states.to(torch.float32) * 2.0\n    return y.to(hidden_states.dtype)\n"
        rewritten = rewrite_reference_to_fp32(ref_src)
        self.assertIn("return y.to(torch.float32)", rewritten)
        self.assertNotIn("hidden_states.dtype", rewritten)

    def test_harness_and_adversarial_python_syntax_valid(self):
        here = os.path.dirname(os.path.abspath(__file__))
        targets = [os.path.join(here, "fi_harness.py"), os.path.join(here, "eval_rules.py")]
        adv_dir = os.path.join(here, "adversarial")
        for fn in sorted(os.listdir(adv_dir)):
            if fn.endswith(".py"):
                targets.append(os.path.join(adv_dir, fn))
        for path in targets:
            py_compile.compile(path, doraise=True)

    def test_load_or_cache_fi_replay_outputs_disk_reuse_and_invalidation(self):
        import contextlib
        import pickle
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock
        from eval_rules import load_or_cache_fi_replay_outputs

        ctx = contextlib.nullcontext()
        mk_val = lambda: [[4.0, 8.0]]
        eq_fn = lambda a, b: a == b
        try:
            import torch

            mk_val = lambda: [torch.tensor([4.0, 8.0], dtype=torch.float32)]
            eq_fn = lambda a, b: bool(torch.equal(a[0], b[0]))
        except ImportError:
            fake_torch = SimpleNamespace(
                save=lambda obj, path: Path(path).write_bytes(pickle.dumps(obj)),
                load=lambda path, map_location=None, weights_only=True: pickle.loads(Path(path).read_bytes()),
            )
            ctx = mock.patch.dict(sys.modules, {"torch": fake_torch})

        with ctx, tempfile.TemporaryDirectory() as td:
            calls = {"n": 0}

            def compute():
                calls["n"] += 1
                return mk_val()

            o1, hit1 = load_or_cache_fi_replay_outputs(
                "rmsnorm_h7168", "def run(x): return x * 2", 1, 101, 15485863, {"m": 16, "n": 7168}, 1, compute, cache_root=td
            )
            self.assertFalse(hit1)
            self.assertEqual(calls["n"], 1)

            o2, hit2 = load_or_cache_fi_replay_outputs(
                "rmsnorm_h7168", "def run(x): return x * 2", 1, 101, 15485863, {"m": 16, "n": 7168}, 1, compute, cache_root=td
            )
            self.assertTrue(hit2)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(eq_fn(o1, o2))

            # Changing reference source text or workload axes MUST miss cache and recompute.
            _, hit3 = load_or_cache_fi_replay_outputs(
                "rmsnorm_h7168", "def run(x): return x * 3", 1, 101, 15485863, {"m": 16, "n": 7168}, 1, compute, cache_root=td
            )
            self.assertFalse(hit3)
            self.assertEqual(calls["n"], 2)

    def test_flashinfer_profile_hotspot_and_ir_reexports(self):
        from eval_rules import (
            capture_torch_subkernel_hotspots,
            export_lowered_ir_artifacts,
            format_subkernel_hotspots,
        )

        self.assertTrue(callable(capture_torch_subkernel_hotspots))
        hot = format_subkernel_hotspots([("mla_stage1", 80.0), ("mla_combine", 20.0)])
        self.assertIn("mla_stage1=80.0%", hot)
        with tempfile.TemporaryDirectory() as src_d, tempfile.TemporaryDirectory() as dst_d:
            ptx = os.path.join(src_d, "mla_stage1.ptx")
            with open(ptx, "w") as f:
                f.write(".version 8.0\n.target sm_80\n")
            out = export_lowered_ir_artifacts([src_d], dst_d)
            self.assertEqual(len(out), 1)
            self.assertEqual(os.path.basename(out[0]), "mla_stage1.ptx")

    def test_skew_and_graph_capture_reexports_and_helpers(self):
        from eval_rules import (
            build_extreme_ragged_seqlens,
            build_skewed_sparse_indices,
            build_zipfian_topk_ids,
            check_graph_capture,
            evaluate_skew_degradation,
            summarize_routing_skew,
        )

        self.assertTrue(callable(check_graph_capture))
        ids = build_zipfian_topk_ids(256, 128, 8, alpha=1.35, seed=2026, empty_expert_fraction=0.25)
        st = summarize_routing_skew(ids, 128)
        self.assertGreaterEqual(st["empty_experts"], 32)
        self.assertGreater(st["imbalance_ratio"], 3.0)

        lens = build_extreme_ragged_seqlens(8, 2048, seed=2026, include_empty=True, hot_share=0.75)
        self.assertEqual(len(lens), 8)
        self.assertLessEqual(sum(lens), 2048)
        self.assertIn(0, lens)
        self.assertGreater(max(lens), 1200)

        sp = build_skewed_sparse_indices(4, 128, 16, 64, alpha=1.3, empty_token_rows=1, seed=2026)
        self.assertEqual(len(sp), 4)
        self.assertEqual(len(sp[0]), 128)

        deg = evaluate_skew_degradation(50.0, 36.7, 50.0, 50.0)
        self.assertTrue(deg["uniform_overfit"])

    def test_skewed_moe_routing_override_pins_local_hot_and_empty_experts(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from eval_rules import build_skewed_moe_routing_override

        inp = {
            "routing_logits": torch.zeros(32, 256, dtype=torch.float32),
            "routing_bias": torch.ones(256, dtype=torch.bfloat16),
            "gemm1_weights": torch.zeros(32, 1, 1, dtype=torch.float32),
            "local_expert_offset": 192,
        }
        ov = build_skewed_moe_routing_override(inp, seed=20261226, alpha=1.35)
        self.assertIsNotNone(ov)
        self.assertIn("routing_logits", ov)
        self.assertIn("routing_bias", ov)
        self.assertTrue(bool((ov["routing_bias"] == 0).all().item()))
        lg = ov["routing_logits"]
        local_means = lg[:, 192:224].mean(dim=0)
        # Hottest global expert is pinned at local_offset (192).
        self.assertEqual(int(lg.mean(dim=0).argmax().item()), 192)
        # At least E_local // 4 = 8 empty experts (<= -25.0) reside inside [192, 224).
        self.assertGreaterEqual(int((local_means <= -25.0).sum().item()), 8)
        self.assertIsNone(build_skewed_moe_routing_override({"x": torch.zeros(4, 4)}))


if __name__ == "__main__":
    unittest.main()
