"""Unified CLI entrypoint: ``kernel-agent-rsi``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ledger import ClosedIndex, freeze_delivery, lint_ledger
from .oracle import byte_floor_check, run_mutant_audit
from .paired import measure_one_worker, run_paired_benchmark
from .preflight import PreflightPolicy, inspect_source
from .pruning import BettingEProcessMonitor, ConformalRiskCalibrator
from .runner import (
    EXIT_DEADLINE,
    collect_attempt,
    follow_attempt,
    prepare_attempt,
    start_attempt,
    status_attempt,
)
from .verdict import DEFAULT_COLD_FLUSH_BYTES, evaluate_results, exit_code_for_verdicts, render_verdict_markdown


def _cpu_selftest_oracle() -> dict:
    """Built-in zero-dependency CPU selftest verifying oracle mutant catching."""
    import math
    import random

    rng = random.Random(42)

    def make_fixture(scale: float) -> list:
        rows, cols = 4, 4
        q = [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]
        k = [[rng.gauss(0.0, 1.0) * scale for _ in range(cols)] for _ in range(rows)]
        v = [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]
        idx = [list(range(rows)) for _ in range(rows)]
        out = [[0.0 for _ in range(cols)] for _ in range(rows)]
        return [q, k, v, idx, out]

    def oracle(args: list) -> list[list[float]]:
        q, k, v, idx, _ = args
        d = len(q[0])
        inv_sqrt = 1.0 / math.sqrt(d)
        out = []
        for t in range(len(q)):
            scores = [sum(q[t][j] * k[s][j] for j in range(d)) * inv_sqrt for s in idx[t]]
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            denom = sum(exps)
            w = [e / denom for e in exps]
            out.append([sum(w[i] * v[idx[t][i]][j] for i in range(len(idx[t]))) for j in range(d)])
        return out

    ops = {
        "clone": lambda x: [r[:] for r in x],
        "copy": lambda dst, src: [dst[i].__setitem__(slice(None), src[i]) for i in range(len(dst))],
        "poison": lambda x: [x[i].__setitem__(slice(None), [float("nan")] * len(x[i])) for i in range(len(x))],
        "zero": lambda x: [x[i].__setitem__(slice(None), [0.0] * len(x[i])) for i in range(len(x))],
        "partial_copy": lambda dst, src: [dst[i].__setitem__(slice(None), src[i]) for i in range(len(dst) // 2)],
        "mutate": lambda x: x[0].__setitem__(0, x[0][0] + 1.0),
        "identity": lambda x: id(x),
        "exact": lambda a, b: a == b,
        "synchronize": lambda: None,
        "equal": lambda a, b: (
            len(a) == len(b)
            and all(
                math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 1e-2 + 1e-2 * abs(y)
                for ra, rb in zip(a, b)
                for x, y in zip(ra, rb)
            )
        ),
    }

    fixtures = [make_fixture(1.0), make_fixture(1.0)]
    return run_mutant_audit(oracle, fixtures, ops)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kernel-agent-rsi", description="Evaluator-first harness for GPU kernel optimization.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # preflight
    pf = sub.add_parser("preflight", help="AST-only static compliance check (never imports candidate).")
    pf.add_argument("source", help="Candidate Python file.")
    pf.add_argument("--policy", help="Optional JSON policy file.")

    # verdict
    vd = sub.add_parser("verdict", help="Evaluate paired.json into 7-state verdicts.")
    vd.add_argument("paired_json", help="Path to paired.json.")
    vd.add_argument("--floor-pct", type=float, default=0.5)
    vd.add_argument("--min-pairs", type=int, default=3)
    vd.add_argument("--markdown", action="store_true", help="Print compact VERDICT Markdown table.")

    # paired
    pr = sub.add_parser("paired", help="Run process-isolated ABBA/BAAB paired benchmark.")
    pr.add_argument("--adapter", required=True)
    pr.add_argument("--control", required=True)
    pr.add_argument("--candidate", required=True)
    pr.add_argument("--cases", required=True, help="Comma-separated positive case IDs.")
    pr.add_argument("--output-dir", required=True)
    pr.add_argument("--procs", type=int, default=4)
    pr.add_argument("--samples", type=int, default=20)
    pr.add_argument("--mode", default="public")
    pr.add_argument("--seed", type=int, default=20260101)
    pr.add_argument("--timing-mode", choices=("cold", "warm"), default="cold")
    pr.add_argument("--monitor", default="noop")
    pr.add_argument("--device-index", type=int, default=0)
    pr.add_argument("--flush-bytes", type=int, default=DEFAULT_COLD_FLUSH_BYTES)
    pr.add_argument("--allow-identical-cases", default="")

    # internal worker
    wk = sub.add_parser("_measure-one", help=argparse.SUPPRESS)
    wk.add_argument("--adapter", required=True)
    wk.add_argument("--source", required=True)
    wk.add_argument("--case", type=int, required=True)
    wk.add_argument("--samples", type=int, required=True)
    wk.add_argument("--mode", required=True)
    wk.add_argument("--seed", type=int, required=True)
    wk.add_argument("--timing-mode", required=True)
    wk.add_argument("--monitor", required=True)
    wk.add_argument("--device-index", type=int, required=True)
    wk.add_argument("--flush-bytes", type=int, required=True)
    wk.add_argument("--evidence-dir", required=True)
    wk.add_argument("--cache-root", required=True)
    wk.add_argument("--preflight-only", action="store_true")

    # oracle-selftest
    sub.add_parser("oracle-selftest", help="Run built-in zero-GPU mutation audit selftest.")

    # byte-floor
    bf = sub.add_parser("byte-floor", help="Check measured runtime against physical byte/launch lower bound.")
    bf.add_argument("--measured-us", type=float, required=True)
    bf.add_argument("--bytes", type=int, required=True)
    bf.add_argument("--bandwidth-gbps", type=float, required=True)
    bf.add_argument("--launch-us", type=float, required=True)
    bf.add_argument("--tolerance", type=float, default=0.05)

    # closed-index
    ci = sub.add_parser("closed-index", help="Search EXPERIMENTS.tsv or render family x case matrix.")
    ci.add_argument("ledger", help="Path to EXPERIMENTS.tsv.")
    ci.add_argument("--case", type=int, action="append", default=[])
    ci.add_argument("--keyword", action="append", default=[])
    ci.add_argument("--closed-only", action="store_true")
    ci.add_argument("--families", action="store_true")

    # ledger-lint
    ll = sub.add_parser("ledger-lint", help="Check EXPERIMENTS.tsv column alignment and duplicates.")
    ll.add_argument("ledger", help="Path to EXPERIMENTS.tsv.")

    # freeze
    fz = sub.add_parser("freeze", help="Write FREEZE.json and SHA256SUMS for a verified delivery.")
    fz.add_argument("--candidate", required=True)
    fz.add_argument("--artifact", action="append", default=[])
    fz.add_argument("--output-dir", required=True)

    # calibrate-crc
    cc = sub.add_parser("calibrate-crc", help="Calibrate monotone threshold index via Conformal Risk Control.")
    cc.add_argument("losses_json", help="JSON file containing a list of loss vectors in [0, 1].")
    cc.add_argument("--alpha", type=float, default=0.10)
    cc.add_argument("--no-mix", action="store_true", help="Disable randomized threshold interpolation.")
    cc.add_argument("--seed", type=int, default=42)

    # monitor-loss
    ml = sub.add_parser("monitor-loss", help="Monitor a bounded [0, 1] loss stream via betting E-process.")
    ml.add_argument("losses_json", help="JSON file containing a list of scalar losses in [0, 1].")
    ml.add_argument("--alpha", type=float, default=0.10)
    ml.add_argument("--delta", type=float, default=0.05)
    ml.add_argument("--prior-weight", type=float, default=1.0)
    ml.add_argument("--max-bet-alarm", type=float, default=0.5)
    ml.add_argument("--max-bet-cert", type=float, default=0.8)

    # run
    rn = sub.add_parser("run", help="Resumable local/SSH job controller.")
    rsub = rn.add_subparsers(dest="action", required=True)
    r_prep = rsub.add_parser("prepare")
    r_prep.add_argument("attempt_dir")
    r_prep.add_argument("--job-id", required=True)
    r_prep.add_argument("--command-json", required=True)
    r_prep.add_argument("--file", action="append", default=[], metavar="REL=PATH")
    r_prep.add_argument("--output", action="append", default=[])
    r_prep.add_argument("--transport", choices=("local", "ssh"), default="local")
    r_prep.add_argument("--ssh-host")
    r_prep.add_argument("--remote-dir")
    r_prep.add_argument("--wait-idle-cmd")

    for act in ("start", "status"):
        rp = rsub.add_parser(act)
        rp.add_argument("attempt_dir")

    rf = rsub.add_parser("follow")
    rf.add_argument("attempt_dir")
    rf.add_argument("--timeout", type=float, default=60.0)

    rc = rsub.add_parser("collect")
    rc.add_argument("attempt_dir")
    rc.add_argument("--destination", required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "preflight":
        policy = PreflightPolicy.from_json(args.policy) if args.policy else PreflightPolicy()
        issues = inspect_source(args.source, policy)
        print(json.dumps({"source": args.source, "passed": not issues, "issues": [i.to_dict() for i in issues]}, indent=2))
        return 1 if issues else 0

    if args.cmd == "verdict":
        data = json.loads(Path(args.paired_json).read_text(encoding="utf-8"))
        rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
        results = evaluate_results(rows, floor_pct=args.floor_pct, min_pairs=args.min_pairs)
        if args.markdown:
            print(render_verdict_markdown(results), end="")
        else:
            print(json.dumps([r.to_dict() for r in results], indent=2))
        return exit_code_for_verdicts(results)

    if args.cmd == "_measure-one":
        measure_one_worker(
            adapter_path=args.adapter,
            source_path=args.source,
            case=args.case,
            samples=args.samples,
            mode=args.mode,
            seed=args.seed,
            timing_mode=args.timing_mode,
            monitor_name=args.monitor,
            device_index=args.device_index,
            flush_bytes=args.flush_bytes,
            evidence_dir=args.evidence_dir,
            cache_root=args.cache_root,
            preflight_only=args.preflight_only,
        )
        return 0

    if args.cmd == "paired":
        cases = [int(c) for c in args.cases.split(",") if c.strip()]
        allow = {int(c) for c in args.allow_identical_cases.split(",") if c.strip()}
        res = run_paired_benchmark(
            adapter_path=args.adapter,
            control_path=args.control,
            candidate_path=args.candidate,
            cases=cases,
            output_dir=args.output_dir,
            procs=args.procs,
            samples=args.samples,
            mode=args.mode,
            seed=args.seed,
            timing_mode=args.timing_mode,
            monitor_name=args.monitor,
            device_index=args.device_index,
            flush_bytes=args.flush_bytes,
            allow_identical_cases=allow,
        )
        print(Path(res["verdict_md"]).read_text(encoding="utf-8"), end="")
        bad = {"INCORRECT", "CHECK_MEASUREMENT"}
        return 2 if any(v["verdict"] in bad for v in res["verdicts"]) else 0

    if args.cmd == "oracle-selftest":
        res = _cpu_selftest_oracle()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 2

    if args.cmd == "byte-floor":
        res = byte_floor_check(
            args.measured_us,
            args.bytes,
            args.bandwidth_gbps,
            args.launch_us,
            tolerance=args.tolerance,
        )
        print(json.dumps(res, indent=2))
        return 2 if res["suspicious"] else 0

    if args.cmd == "closed-index":
        idx = ClosedIndex.from_tsv(args.ledger)
        if args.families:
            cases = args.case or [1, 2, 3, 4, 5, 6]
            print(idx.render_family_matrix(cases))
            return 0
        hits = idx.search(cases=args.case, keywords=args.keyword, closed_only=args.closed_only)
        print(f"{len(hits)} rows")
        for r in hits:
            print(f"{r['id']:<16} {r['decision']:<18} {r['mechanism_family']:<20} {r['hypothesis']}")
        return 0

    if args.cmd == "ledger-lint":
        res = lint_ledger(args.ledger)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "freeze":
        res = freeze_delivery(args.candidate, args.artifact, args.output_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "calibrate-crc":
        vectors = json.loads(Path(args.losses_json).read_text(encoding="utf-8"))
        if not isinstance(vectors, list) or not vectors or not isinstance(vectors[0], list):
            print("calibrate-crc: expected nonempty JSON list of loss vectors", file=sys.stderr)
            return 2
        cal = ConformalRiskCalibrator(
            n_grid=len(vectors[0]),
            alpha=args.alpha,
            use_mix=not args.no_mix,
            seed=args.seed,
        )
        for vec in vectors:
            cal.update(vec)
        print(json.dumps(cal.state().to_dict(), indent=2))
        return 0

    if args.cmd == "monitor-loss":
        losses = json.loads(Path(args.losses_json).read_text(encoding="utf-8"))
        if not isinstance(losses, list):
            print("monitor-loss: expected JSON list of scalar losses", file=sys.stderr)
            return 2
        mon = BettingEProcessMonitor(
            alpha=args.alpha,
            delta=args.delta,
            prior_weight=args.prior_weight,
            max_bet_alarm=args.max_bet_alarm,
            max_bet_cert=args.max_bet_cert,
        )
        for item in losses:
            mon.update(float(item))
        st = mon.state()
        print(json.dumps(st.to_dict(), indent=2))
        return 2 if st.alarmed else 0

    if args.cmd == "run":
        if args.action == "prepare":
            files = dict(item.split("=", 1) for item in args.file)
            res = prepare_attempt(
                args.attempt_dir,
                job_id=args.job_id,
                command=json.loads(args.command_json),
                files=files,
                expected_outputs=args.output,
                transport=args.transport,
                ssh_host=args.ssh_host,
                remote_dir=args.remote_dir,
                wait_idle_cmd=args.wait_idle_cmd,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.action == "start":
            print(json.dumps(start_attempt(args.attempt_dir), indent=2))
            return 0
        if args.action == "status":
            print(json.dumps(status_attempt(args.attempt_dir), indent=2))
            return 0
        if args.action == "follow":
            res = follow_attempt(args.attempt_dir, timeout_s=args.timeout)
            print(json.dumps(res, indent=2))
            if res["state"] == "DEADLINE_REACHED":
                return EXIT_DEADLINE
            return 0 if res["state"] == "SUCCEEDED" else 2
        if args.action == "collect":
            res = collect_attempt(args.attempt_dir, args.destination)
            print(json.dumps(res, indent=2))
            return 0 if res["verified"] else 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
