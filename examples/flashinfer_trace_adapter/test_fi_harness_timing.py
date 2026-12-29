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
        per_case = 2 * SAMPLES if n_samples == 2 * SAMPLES else 2 * n_samples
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


if __name__ == "__main__":
    unittest.main()
