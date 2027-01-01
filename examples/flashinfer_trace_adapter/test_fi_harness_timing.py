#!/usr/bin/env python3
"""The resident worker and the isolated bench commands of the WSL adapter spec must apply one
timing mode, and cached references must follow the definition. fi_harness.py runs here on a
stand-in torch: no GPU and no kernel."""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import uuid
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(HERE, "adapter-spec.mla-decode.wsl.json")
SAMPLES = 3
REAL = object()  # an override that keeps the harness's own function


def run_harness(argv, call, requests=(), torch=None, overrides=None):
    """Load fi_harness with argv, run call(module) and return (stdout JSON lines, flush count)."""
    torch = torch or mock.MagicMock()
    torch.cuda.Event.elapsed_time.return_value = 0.001
    spec = importlib.util.spec_from_file_location("fi_harness_under_test", os.path.join(HERE, "fi_harness.py"))
    fi = importlib.util.module_from_spec(spec)
    out = io.StringIO()
    stdin = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    with mock.patch.dict(sys.modules, {"torch": torch}), mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ):
        spec.loader.exec_module(fi)
        stubs = {
            "load_workload": lambda case: {},
            "build_inputs": lambda *a, **k: ({}, []),
            "_apply_fi_skew_profile": lambda *a, **k: None,
            "query_set_b": lambda *a, **k: {},
            "query_set_replay": lambda *a, **k: {},
            "_draw_fresh_set": lambda *a, **k: {},
            "_snapshot_history": lambda *a, **k: ({}, []),
            "_find_stateful_carry_keys": lambda *a, **k: [],
            "load_candidate": lambda: lambda **k: None,
            "_load_candidate_from": lambda path: lambda **k: None,
            "_sha256_file": lambda path: "0" * 64,
            "_build_reference_bundle": lambda *a, **k: {},
            "reference_fn": lambda defn: lambda **k: None,
            "as_tuple": lambda *a: (),
            "_run_candidate_checks": lambda *a, **k: ([], False, None, {}),
            "_bench_output_sig": lambda *a: 0.0,
            "run_post_bench_replay": lambda *a, **k: None,
            "verify_readonly_history_intact": lambda *a, **k: None,
            "environment_protocol": lambda monitor: {},
            "artifact_doc": lambda *a: "",
            "kernel_binaries": lambda: [],
            "preload_gpu": lambda *a: None,
        }
        stubs.update(overrides or {})
        stubs = {name: stub for name, stub in stubs.items() if stub is not REAL}
        with mock.patch.multiple(fi, **stubs), mock.patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(out):
            call(fi)
    replies = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]
    assert torch.empty.return_value.zero_.call_count == 0, "dirty empty().zero_() L2 flush must not be used"
    assert torch.ones.return_value.zero_.call_count == 0, "dirty ones().zero_() L2 flush must not be used"
    return replies, torch.sum.call_count


def spec_argv(key, timing_mode):
    with open(SPEC) as f:
        cmd = json.load(f)[key]
    values = {
        "{spec_dir}": HERE, "{source}": __file__, "{case}": "1", "{cases}": "1,2", "{seed}": "7",
        "{cache_dir}": "", "{samples}": str(SAMPLES), "{flush_bytes}": "4096", "{timing_mode}": timing_mode,
    }
    for name, value in values.items():
        cmd = [part.replace(name, value) for part in cmd]
    return cmd[1:]  # drop the interpreter


class TimingModeTest(unittest.TestCase):
    def test_bench_commands_flush_only_when_cold(self):
        for timing_mode, per_case in (("warm", 0), ("cold", SAMPLES)):
            with self.subTest(command="bench_cmd", timing_mode=timing_mode):
                replies, flushes = run_harness(spec_argv("bench_cmd", timing_mode), lambda fi: fi.cmd_bench({}))
                self.assertEqual(flushes, 2 * per_case)
                self.assertEqual(replies[-1]["pre_call_flushes"], per_case)
            with self.subTest(command="bench_multi_cmd", timing_mode=timing_mode):
                replies, flushes = run_harness(spec_argv("bench_multi_cmd", timing_mode), lambda fi: fi.cmd_bench_multi({}))
                self.assertEqual(flushes, 4 * per_case)
                self.assertEqual([c["pre_call_flushes"] for c in replies[-1]["cases"].values()], [per_case] * 2)

    def test_resident_worker_flushes_only_when_cold(self):
        argv = spec_argv("bench_cmd", "cold")
        argv = [argv[0], "resident"] + argv[2:8]  # script, action, definition/workloads/dataset flags
        for timing_mode, want in (("warm", 0), ("cold", SAMPLES)):
            with self.subTest(timing_mode=timing_mode):
                request = {"id": 1, "case": 1, "seed": 7, "samples": SAMPLES, "timing_mode": timing_mode,
                           "flush_bytes": 4096, "source_path": __file__}
                with mock.patch("os.makedirs"), mock.patch("os.path.exists", return_value=False):
                    replies, flushes = run_harness(argv, lambda fi: fi.cmd_resident({}), [request])
                self.assertTrue(replies[0]["ok"], replies[0].get("error"))
                result = replies[0]["result"]
                self.assertEqual(flushes, 2 * want)
                self.assertEqual((result["cold_protocol"] or {}).get("pre_call_flushes", 0), want)


class PreloadTest(unittest.TestCase):
    """The GPU must be loaded after the warm-ups and before the first sample on every timing path."""

    def assert_loaded_before_samples(self, argv, action, per_case_warmups, cases, requests=()):
        events = []
        call = lambda **k: events.append("call")
        with mock.patch("os.makedirs"), mock.patch("os.path.exists", return_value=False):
            run_harness(argv, action, requests, overrides={
                "_RECORD": lambda event: events.append("sample"),
                "preload_gpu": lambda *a: events.append("load"),
                "load_candidate": lambda: call, "_load_candidate_from": lambda path: call,
            })
        case = ["call"] * per_case_warmups + ["load"] + ["sample", "call", "sample"] * SAMPLES + ["call"] * min(SAMPLES, 3)
        self.assertEqual(events, case * cases)

    def test_every_timing_path(self):
        self.assert_loaded_before_samples(spec_argv("bench_cmd", "cold"), lambda fi: fi.cmd_bench({}), 3, 1)
        self.assert_loaded_before_samples(spec_argv("bench_multi_cmd", "cold"), lambda fi: fi.cmd_bench_multi({}), 3, 2)
        argv = spec_argv("bench_cmd", "cold")
        request = {"id": 1, "case": 1, "seed": 7, "samples": SAMPLES, "timing_mode": "cold", "flush_bytes": 4096, "source_path": __file__}
        self.assert_loaded_before_samples([argv[0], "resident"] + argv[2:8], lambda fi: fi.cmd_resident({}), 2, 1, [request])

    def test_load_lasts_and_warm_mode_rewarms(self):
        for cold, calls in ((True, 0), (False, 1)):
            with self.subTest(cold=cold):
                fn, flush, sink, clock = mock.Mock(), mock.Mock(), mock.Mock(), iter(range(100))
                torch_mock = mock.MagicMock()
                def load(fi):
                    with mock.patch.object(fi.time, "perf_counter", lambda: next(clock) * 0.2 / 4):
                        fi.preload_gpu(flush, fn, {}, cold, sink)
                run_harness(spec_argv("bench_cmd", "cold"), load, torch=torch_mock, overrides={"preload_gpu": REAL})
                self.assertEqual(torch_mock.sum.call_count, 3 * 8)
                self.assertEqual(flush.zero_.call_count, 0)
                self.assertEqual(fn.call_count, calls)


class SyncWallTest(unittest.TestCase):
    """The synchronized wall time alternates query sets, flushes only when cold and spends few calls on slow kernels."""

    def test_repetitions_flushes_and_floor(self):
        for gpu_us, samples, reps in ((60_000.0, 10, 1), (20_000.0, 10, 2), (5.0, 10, 3), (5.0, 2, 2), (5.0, 0, 0)):
            for cold in (True, False):
                with self.subTest(gpu_us=gpu_us, samples=samples, cold=cold):
                    events, got, torch_mock = [], [], mock.MagicMock()
                    x = mock.Mock()
                    x.copy_.side_effect = events.append

                    def measure(fi):
                        got.append(fi.measure_fi_sync_wall_us(
                            lambda **k: events.append("call"), {"x": x}, ["x"], {"x": "A"}, {"x": "B"},
                            mock.Mock(), mock.Mock(), cold, samples, gpu_us, [1.0, 9.0e9]))

                    run_harness(spec_argv("bench_cmd", "cold"), measure, torch=torch_mock,
                                overrides={"_SYNC": lambda: events.append("sync")})
                    self.assertEqual(events, sum((["AB"[w % 2], "sync", "call", "sync"] for w in range(reps)), []))
                    self.assertEqual(torch_mock.sum.call_count, reps if cold else 0)
                    self.assertGreaterEqual(got[0], 4.5e9)  # never below the median host call


class BatchedCleanTimingTest(unittest.TestCase):
    """Sampling loops must not call host syncs between events, and warm mode guards the queue via _sleep."""

    def assert_no_inner_sync(self, argv, action, requests=(), n_samples=SAMPLES):
        events = []
        torch_mock = mock.MagicMock()
        torch_mock.is_tensor.return_value = False
        torch_mock.cuda.Event.elapsed_time.return_value = 0.001
        with mock.patch("os.makedirs"), mock.patch("os.path.exists", return_value=False):
            run_harness(argv, action, requests, torch=torch_mock, overrides={
                "_RECORD": lambda ev: events.append("rec"),
                "_SYNC": lambda: events.append("sync"),
                "_EV_SYNC": lambda ev: events.append("ev_sync"),
                "capture_torch_subkernel_hotspots": lambda *a: "",
                "bytes_moved": lambda *a: 1024,
            })
        self.assertNotIn("ev_sync", events)
        # Check no host sync occurs between the first and last _RECORD inside any single case.
        if n_samples == 2 * SAMPLES:
            # bench_multi runs 2 cases sequentially: assert each case's [first..last] rec window has zero sync
            rec_idxs = [i for i, e in enumerate(events) if e == "rec"]
            self.assertEqual(len(rec_idxs), 2 * n_samples)
            for off in (0, 2 * SAMPLES):
                seg = events[rec_idxs[off]:rec_idxs[off + 2 * SAMPLES - 1] + 1]
                self.assertNotIn("sync", seg)
                self.assertEqual(events[rec_idxs[off + 2 * SAMPLES - 1] + 1], "sync")
        else:
            first_rec = events.index("rec")
            last_rec = len(events) - 1 - events[::-1].index("rec")
            self.assertEqual(events.count("rec"), 2 * n_samples)
            self.assertNotIn("sync", events[first_rec:last_rec + 1])
            self.assertEqual(events[last_rec + 1], "sync")
        return torch_mock

    def test_every_timing_path_batches_without_inner_sync(self):
        self.assert_no_inner_sync(spec_argv("bench_cmd", "cold"), lambda fi: fi.cmd_bench({}))
        self.assert_no_inner_sync(spec_argv("bench_multi_cmd", "cold"), lambda fi: fi.cmd_bench_multi({}), n_samples=2 * SAMPLES)
        argv_bm = spec_argv("bench_cmd", "cold")
        req = {"id": 1, "case": 1, "seed": 7, "samples": SAMPLES, "timing_mode": "cold", "flush_bytes": 4096, "source_path": __file__}
        self.assert_no_inner_sync([argv_bm[0], "resident"] + argv_bm[2:8], lambda fi: fi.cmd_resident({}), [req])
        self.assert_no_inner_sync(
            [argv_bm[0], "profile"] + argv_bm[2:8] + ["--source", __file__, "--cases", "1"],
            lambda fi: fi.profile_case({}, 1, {}, lambda **k: None, {}),
            n_samples=20,
        )

    def test_warm_mode_uses_sleep_guard_and_skips_flush(self):
        torch_mock = self.assert_no_inner_sync(spec_argv("bench_cmd", "warm"), lambda fi: fi.cmd_bench({}))
        self.assertEqual(torch_mock.sum.call_count, 0)
        self.assertEqual(torch_mock.cuda._sleep.call_count, SAMPLES)
        argv_bm = spec_argv("bench_cmd", "warm")
        req = {"id": 1, "case": 1, "seed": 7, "samples": SAMPLES, "timing_mode": "warm", "flush_bytes": 4096, "source_path": __file__}
        torch_res = self.assert_no_inner_sync([argv_bm[0], "resident"] + argv_bm[2:8], lambda fi: fi.cmd_resident({}), [req])
        self.assertEqual(torch_res.sum.call_count, 0)
        self.assertEqual(torch_res.cuda._sleep.call_count, SAMPLES)


def file_torch():
    """A stand-in torch whose save/load go through real files."""
    torch = mock.MagicMock()

    def save(value, path):
        with open(path, "w") as f:
            json.dump(value, f)

    def load(path, **_):
        with open(path) as f:
            return json.load(f)

    torch.save, torch.load = save, load
    return torch


class ReferenceCacheTest(unittest.TestCase):
    """A changed definition must not be answered from reference outputs cached for the old one."""

    def setUp(self):
        self.name = "karsi-test-" + uuid.uuid4().hex
        self.addCleanup(shutil.rmtree, os.path.join("/tmp", "karsi-fi-ref-cache-v2", self.name), True)
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def argv(self, action, version):
        definition = os.path.join(self.dir, "definition.json")
        with open(definition, "w") as f:
            f.write(version)
        workloads = os.path.join(self.dir, "workloads.jsonl")
        with open(workloads, "w") as f:
            f.write("{}")
        return ["fi_harness.py", action, "--definition", definition, "--workloads", workloads, "--dataset-root", self.dir]

    def test_resident_reference(self):
        seen = []

        def checks(defn, inputs, fresh, set_a, set_b, seed, fn, ref, *a, **k):
            seen.append(ref["version"])
            return [], False, None, {}

        torch = file_torch()
        for version in ("v1", "v2"):
            run_harness(
                self.argv("resident", version),
                lambda fi: fi.cmd_resident({"name": self.name}),
                [{"id": 1, "case": 1, "seed": 7, "samples": 1, "source_path": __file__}],
                torch=torch,
                overrides={
                    "_build_reference_bundle": lambda *a, **k: {"version": version},
                    "_load_ref": lambda path: torch.load(path),
                    "_run_candidate_checks": checks,
                    "_sha256_file": REAL,  # the cache key is built from real file contents
                },
            )
        self.assertEqual(seen, ["v1", "v2"])

    def test_the_worker_keeps_the_case_it_makes_room_for(self):
        built, checked = [], []

        def checks(*_args, make_room, **_kw):
            checked.append(1)
            if len(checked) == 2:
                make_room()
            return [], False, None, {}

        run_harness(
            self.argv("resident", "v1"),
            lambda fi: fi.cmd_resident({"name": self.name}),
            [{"id": i, "case": case, "seed": 7, "samples": 1, "source_path": __file__} for i, case in enumerate((1, 2, 1, 2))],
            torch=file_torch(),
            overrides={
                "load_workload": lambda case: case,
                "build_inputs": lambda _defn, case, _seed: built.append(case) or ({}, []),
                "_run_candidate_checks": checks,
            },
        )
        self.assertEqual(built, [1, 2, 1])

    def test_replay_reference(self):
        torch = file_torch()
        errors = []
        defn = {"name": self.name, "reference": "same source", "outputs": {"y": {}}}
        skew = ["--workload-profile", "skew", "--zipf-alpha"]
        steps = (("v1", {}, []), ("v2", {}, []), ("v2", {"KARSI_QUERY_B_SEED_OFFSET": "11"}, []),
                 ("v2", {}, [*skew, "1.301"]), ("v2", {}, [*skew, "1.302"]))
        for step, (version, env, flags) in enumerate(steps):
            with mock.patch.dict(os.environ, {"KARSI_FI_REPLAY_CACHE_DIR": self.dir, **env}):
                output = mock.MagicMock()
                output.detach.return_value.cpu.return_value = f"answer {step}"
                output.clone.return_value = f"answer {step}"
                run_harness(
                    self.argv("bench", version) + flags,
                    lambda fi: errors.append(fi.run_post_bench_replay(defn, {}, {}, [], 7, lambda **k: None, case_id=1)),
                    torch=torch,
                    overrides={
                        "run_post_bench_replay": REAL,
                        "_sha256_file": REAL,
                        "resolve_axes": lambda *a: {},
                        "reference_fn": lambda d: lambda **k: None,
                        "as_tuple": lambda *a: (output,),
                        "compare": lambda name, got, want: None if got == want else f"{got} != {want}",
                    },
                )
        self.assertEqual(errors, [None] * len(steps))

    def test_n78_n79_n80_n81_n88_regressions(self):
        # N88: ref_identity_digest must change when safetensors blob or KARSI_DISABLE_TL_PROBES changes.
        blob_path = os.path.join(self.dir, "weights.safetensors")
        with open(blob_path, "wb") as f:
            f.write(b"blob-v1")
        wl_file = os.path.join(self.dir, "wl_blob.jsonl")
        with open(wl_file, "w") as f:
            f.write(json.dumps({"inputs": {"w": {"type": "safetensors", "path": "weights.safetensors", "tensor_key": "w"}}}) + "\n")
        defn_file = os.path.join(self.dir, "def_blob.json")
        with open(defn_file, "w") as f:
            f.write("{}")

        digests = []
        argv_d = ["fi_harness.py", "bench", "--definition", defn_file, "--workloads", wl_file, "--dataset-root", self.dir]
        run_harness(argv_d, lambda fi: digests.append(fi.ref_identity_digest()), overrides={"_sha256_file": REAL})
        with open(blob_path, "wb") as f:
            f.write(b"blob-v2-modified")
        run_harness(argv_d, lambda fi: digests.append(fi.ref_identity_digest()), overrides={"_sha256_file": REAL})
        with mock.patch.dict(os.environ, {"KARSI_DISABLE_TL_PROBES": "1"}):
            run_harness(argv_d, lambda fi: digests.append(fi.ref_identity_digest()), overrides={"_sha256_file": REAL})
        self.assertEqual(len(set(digests)), 3, digests)

        # N79: KARSI_DISABLE_TL_PROBES=1 must NOT report restored_replay_exact=True.
        with mock.patch.dict(os.environ, {"KARSI_DISABLE_TL_PROBES": "1"}):
            meta_box = []
            run_harness(
                argv_d,
                lambda fi: meta_box.append(
                    fi._evaluate_stateful_gates(
                        {"outputs": {"y": {}}}, {}, [], {}, lambda **k: (), None, {}, {}, {}, False
                    )[0]
                ),
                overrides={"verify_readonly_history_intact": lambda *a, **k: None},
            )
            self.assertNotIn("restored_replay_exact", meta_box[0])

        # N81: _profile_ref_suffix must distinguish standard, skew, and both.
        sufs = []
        run_harness(
            argv_d,
            lambda fi: sufs.extend([
                fi._profile_ref_suffix("standard", 1.3),
                fi._profile_ref_suffix("skew", 1.3),
                fi._profile_ref_suffix("both", 1.3),
            ]),
        )
        self.assertEqual(len(set(sufs)), 3, sufs)

        # N80 & N81: resident replay cache keys include profile + replay_seed_offset, skew eviction evicts 4-tuple,
        # and resident oracle paths isolate standard vs both vs skew.
        torch = file_torch()
        seen_oracles = []
        rep_calls = []

        def _fake_checks(defn, inputs, fresh, set_a, set_b, seed, fn, ref, *a, **k):
            return [], False, {"expected": [1.0], "output": [1.0]}, {"history_canary_passed": True}

        def _track_replay(defn, wl, inputs, fresh, seed, fn, ref_fn=None, cached_replay=None, case_id=None):
            rep_calls.append(cached_replay)
            return None

        reqs = [
            {"id": 1, "case": 1, "seed": 7, "samples": 1, "source_path": __file__, "workload_profile": "standard"},
            {"id": 2, "case": 1, "seed": 7, "samples": 1, "source_path": __file__, "workload_profile": "both", "zipf_alpha": 1.3},
            {"id": 3, "case": 1, "seed": 7, "samples": 1, "source_path": __file__, "workload_profile": "skew", "zipf_alpha": 1.3},
        ]
        hist_side = iter([None, None, "history_canary: mutated in skew"])
        replies, _ = run_harness(
            self.argv("resident", "v1"),
            lambda fi: fi.cmd_resident({"name": self.name}),
            reqs,
            torch=torch,
            overrides={
                "_build_reference_bundle": lambda *a, **k: {"version": "v1", "A": [1], "B": [1]},
                "_load_ref": lambda path: torch.load(path),
                "_run_candidate_checks": _fake_checks,
                "run_post_bench_replay": _track_replay,
                "verify_readonly_history_intact": lambda *a, **k: next(hist_side),
                "_sha256_file": REAL,
            },
        )
        seen_oracles = [r["result"]["oracle_out_path"] for r in replies]
        self.assertEqual(len(set(seen_oracles)), 3, seen_oracles)
        self.assertTrue(any("_both_a1p3" in p for p in seen_oracles))
        self.assertTrue(any("_skew_a1p3" in p for p in seen_oracles))
        self.assertFalse(replies[2]["result"]["correct"])
        self.assertEqual(replies[2]["result"]["error_stage"], "stateful_integrity")

        # N78: compare() rejects ref Inf vs cand finite, ref -Inf vs cand +Inf, and ref NaN vs cand finite.
        class _MiniT:
            def __init__(self, vals, dtype="torch.float32", device="cuda"):
                self.vals = list(vals)
                self.shape = (len(self.vals),)
                self.dtype = dtype
                self.device = type("D", (), {"type": device})()

            def numel(self):
                return len(self.vals)

            def detach(self):
                return self

            def float(self):
                return self

            def cpu(self):
                return self

            def abs(self):
                return _MiniT([abs(x) for x in self.vals], self.dtype, self.device.type)

            def flatten(self):
                return self

            def any(self):
                return any(self.vals)

            def all(self):
                return all(self.vals)

            def sum(self):
                return sum(int(bool(v)) if self.dtype == "torch.bool" else v for v in self.vals)

            def max(self):
                return max(self.vals)

            def __sub__(self, other):
                return _MiniT([a - b for a, b in zip(self.vals, other.vals)], self.dtype, self.device.type)

            def __mul__(self, scalar):
                return _MiniT([x * scalar for x in self.vals], self.dtype, self.device.type)

            def __rmul__(self, scalar):
                return self.__mul__(scalar)

            def __add__(self, other):
                ov = other.vals if isinstance(other, _MiniT) else [other] * len(self.vals)
                return _MiniT([a + b for a, b in zip(self.vals, ov)], self.dtype, self.device.type)

            def __radd__(self, scalar):
                return self.__add__(scalar)

            def __gt__(self, other):
                return _MiniT([a > b for a, b in zip(self.vals, other.vals)], "torch.bool", self.device.type)

            def __or__(self, other):
                return _MiniT([a or b for a, b in zip(self.vals, other.vals)], "torch.bool", self.device.type)

            def __and__(self, other):
                return _MiniT([a and b for a, b in zip(self.vals, other.vals)], "torch.bool", self.device.type)

            def __eq__(self, other):
                ov = other.vals if isinstance(other, _MiniT) else [other] * len(self.vals)
                return _MiniT([a == b for a, b in zip(self.vals, ov)], "torch.bool", self.device.type)

            def __ne__(self, other):
                ov = other.vals if isinstance(other, _MiniT) else [other] * len(self.vals)
                return _MiniT([a != b for a, b in zip(self.vals, ov)], "torch.bool", self.device.type)

            def __invert__(self):
                return _MiniT([not v for v in self.vals], "torch.bool", self.device.type)

            def __getitem__(self, mask):
                if isinstance(mask, _MiniT):
                    return _MiniT([v for v, m in zip(self.vals, mask.vals) if m], self.dtype, self.device.type)
                return self.vals[mask]

            def __setitem__(self, mask, val):
                if isinstance(mask, _MiniT):
                    for i, m in enumerate(mask.vals):
                        if m:
                            self.vals[i] = val

        import math as _m
        t_cmp = mock.MagicMock()
        t_cmp.float32 = "torch.float32"
        t_cmp.bool = "torch.bool"
        t_cmp.isinf.side_effect = lambda t: _MiniT([_m.isinf(x) for x in t.vals], "torch.bool", t.device.type)
        t_cmp.isnan.side_effect = lambda t: _MiniT([_m.isnan(x) for x in t.vals], "torch.bool", t.device.type)
        t_cmp.isfinite.side_effect = lambda t: _MiniT([_m.isfinite(x) for x in t.vals], "torch.bool", t.device.type)
        t_cmp.sign.side_effect = lambda t: _MiniT([1.0 if x > 0 else (-1.0 if x < 0 else 0.0) for x in t.vals], t.dtype, t.device.type)
        t_cmp.nonzero.side_effect = lambda t: _MiniT([i for i, v in enumerate(t.vals) if v], "torch.int64", t.device.type)

        cmp_errs = []
        run_harness(
            argv_d,
            lambda fi: cmp_errs.extend([
                fi.compare("inf_vs_fin", _MiniT([0.0]), _MiniT([float("-inf")])),
                fi.compare("opp_inf", _MiniT([float("inf")]), _MiniT([float("-inf")])),
                fi.compare("nan_ref", _MiniT([0.0]), _MiniT([float("nan")])),
                fi.compare("same_inf", _MiniT([float("-inf")]), _MiniT([float("-inf")])),
            ]),
            torch=t_cmp,
            overrides={"check_reference_locked_dtype": lambda *a: None, "resolve_reference_tolerance": lambda *a: ("float", 1e-4, 1e-4)},
        )
        self.assertIsNotNone(cmp_errs[0])
        self.assertIsNotNone(cmp_errs[1])
        self.assertIsNotNone(cmp_errs[2])
        self.assertIsNone(cmp_errs[3])


if __name__ == "__main__":
    unittest.main()
