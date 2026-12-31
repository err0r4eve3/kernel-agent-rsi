"""Runs the probes of an operator contract and reports each of them.

Every contract in examples/*/contracts holds a copy of this file, because a contract has to work without the
repository. After a change, write the copies with: go test ./internal/harness -run TestShippedContracts -args -update

Before each probe it prints "run <name>" on stdout, and after it "ok <name>" or "failed <name>". A failure also gives
one line on stderr: "[<precondition>: ]<name>: <what is wrong>". See readProbes in internal/harness/op_contract.go.
The exit code is 0 when every probe passed, 77 without a GPU, 70 when no probe got a kernel that runs, and 1 otherwise.
"""

KARSI_NOT_BUILT = 70


def _karsi_load_mod(tag, path):
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


def _karsi_copy(t):
    # Tensor.clone() packs a view with gaps into contiguous memory, which would hide every stride probe.
    # Copy the whole storage and keep the offset and the strides.
    import torch
    if not isinstance(t, torch.Tensor):
        return t
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(
        t.untyped_storage().clone(), t.storage_offset(), t.size(), t.stride())


def _karsi_size(case):
    return sum(t.numel() for t in case["args"] if hasattr(t, "numel"))


def _karsi_reason(exc):
    # The last line of a compiler error is the reason. The lines before it are a place and an excerpt of the source.
    lines = [x.strip() for x in str(exc).splitlines() if x.strip()]
    text = f"{lines[-1]} | {lines[0]}" if len(lines) > 1 else "".join(lines)
    return f"{type(exc).__name__}: {text}"


def _karsi_ran(exc):
    """Tells whether the kernel had been built. It had not when Triton itself raised the exception, unless the driver
    refused the launch: that error comes from Triton too, with a prefix of its own."""
    if str(exc).startswith("Triton Error ["):
        return True
    tb = exc.__traceback__
    while tb is not None:
        if str(tb.tb_frame.f_globals.get("__name__")).split(".")[0] == "triton":
            return False
        tb = tb.tb_next
    return True


def _unravel(flat_i, shp):
    out = []
    rem = int(flat_i)
    for d in reversed(shp):
        dd = max(1, int(d))
        out.append(rem % dd)
        rem //= dd
    return tuple(reversed(out))


def _loc_detail(rf, gf, bad_m, diff_t):
    shp = tuple(int(d) for d in rf.shape)
    parts = [f"shape={shp}"]
    rf1, gf1, bm1 = rf.reshape(-1), gf.reshape(-1), bad_m.reshape(-1)
    fi = int(bm1.nonzero(as_tuple=False)[0].item())
    md = diff_t.reshape(-1).clone()
    md[~bm1] = -1.0
    wi = fi if (bool(md.isnan().any().item()) or bool(md.isinf().any().item())) else int(md.argmax().item())
    wg, wr = float(gf1[wi].item()), float(rf1[wi].item())
    rs = f" ratio={wg / wr:.4g}" if (abs(wr) >= 1e-6 and abs(wg) < 1e30 and wg == wg) else ""
    parts.append(f"worst_at={_unravel(wi, shp)} got={wg:.4g} ref={wr:.4g}{rs}")
    if fi != wi:
        parts.append(f"first_at={_unravel(fi, shp)} got={float(gf1[fi].item()):.4g} ref={float(rf1[fi].item()):.4g}")
    if len(shp) >= 2 and 1 < shp[0] <= 16:
        p0 = bad_m.reshape(shp[0], -1)
        sn = int(p0.shape[1])
        parts.append("by_dim0=[" + ", ".join(f"{b}:{int(p0[b].sum().item())}/{sn}" for b in range(shp[0])) + "]")
    return "; ".join(parts)


def _karsi_difference(ref_out, got_out):
    """Says how the outputs differ from those of the control, or returns None."""
    import torch
    ref_tup = ref_out if isinstance(ref_out, (tuple, list)) else (ref_out,)
    got_tup = got_out if isinstance(got_out, (tuple, list)) else (got_out,)
    if len(ref_tup) != len(got_tup):
        return f"output arity {len(got_tup)} != {len(ref_tup)}"
    for oidx, (ro, go) in enumerate(zip(ref_tup, got_tup)):
        rf, gf = ro.float(), go.float()
        if rf.shape != gf.shape:
            return f"out[{oidx}] shape {tuple(gf.shape)} != {tuple(rf.shape)}"
        both_ninf = torch.isneginf(rf) & torch.isneginf(gf)
        diff = (rf - gf).abs()
        diff = torch.where(both_ninf, torch.zeros_like(diff), diff)
        nan_or_inf = torch.isnan(diff) | torch.isinf(diff)
        if bool(nan_or_inf.any().item()):
            det = _loc_detail(rf, gf, nan_or_inf, diff)
            return f"out[{oidx}] NaN/Inf mismatch ({int(nan_or_inf.sum().item())}/{diff.numel()}; {det})"
        bad_mask = diff > 0.02 + 0.02 * rf.abs()
        bad = int(bad_mask.sum().item())
        if bad > 0:
            det = _loc_detail(rf, gf, bad_mask, diff)
            return f"out[{oidx}] {bad}/{diff.numel()} elements outside tol (max_abs_err={float(diff.max().item()):.4g}; {det})"
    return None


def _karsi_problem(case, ref_out, candidate, purity_rule):
    """Runs the candidate on one probe. Returns None, or the precondition that the probe measured, what is wrong, and
    whether the kernel had been built."""
    import torch
    cargs = case["args"]
    cand_args = [_karsi_copy(t) for t in cargs]
    snap_args = [t.clone() if isinstance(t, torch.Tensor) else None for t in cand_args]
    try:
        got_out = candidate(case.get("init_kwargs") or {}, cand_args)
        torch.cuda.synchronize()
    except BaseException as exc:  # SystemExit too: a candidate must not choose the exit code
        ran = _karsi_ran(exc)
        return "", f"candidate {'raised' if ran else 'did not build:'} {_karsi_reason(exc)}", ran
    if case.get("check_input_immutability"):
        for idx, (orig, after) in enumerate(zip(snap_args, cand_args)):
            if orig is not None and not torch.equal(orig, after):
                return purity_rule, f"mutated input arg[{idx}] in place", True
    difference = _karsi_difference(ref_out, got_out)
    return None if difference is None else ("", difference, True)


def _karsi_device_works():
    import torch
    try:
        return int((torch.zeros(1, device="cuda") + 1).item()) == 1
    except Exception:
        return False


def _karsi_main(make_cases, check_static, style, load_rule, purity_rule):
    import argparse
    import pathlib
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--case", default="")
    args = ap.parse_args()
    issues = check_static(pathlib.Path(args.candidate).read_text(encoding="utf-8"))
    if issues:
        print("; ".join(str(x) for x in issues), file=sys.stderr)
        sys.exit(1)
    try:
        import torch
    except Exception:
        sys.exit(77)
    if not torch.cuda.is_available():
        sys.exit(77)

    def runner(mod):
        if style == "flashinfer_run":
            return lambda ikw, cargs: mod.run(*cargs)
        return lambda ikw, cargs: mod.Model(**ikw).to("cuda").eval()(*cargs)

    cases = make_cases("cuda")
    if args.case and args.case != "micro_suite":
        cases = [c for c in cases if c.get("name") == args.case]
    cases.sort(key=_karsi_size)  # so the first failure has the smallest inputs
    control = runner(_karsi_load_mod("karsi_ctrl", args.control))
    refs = []
    for c in cases:
        cargs = c["args"]
        refs.append(control(c.get("init_kwargs") or {}, [_karsi_copy(t) for t in cargs]))
    try:
        candidate = runner(_karsi_load_mod("karsi_cand", args.candidate))
    except BaseException as exc:  # SystemExit too: a candidate must not choose the skip code 77
        print(f"{load_rule}: candidate failed to load: {_karsi_reason(exc)}", file=sys.stderr)
        sys.exit(KARSI_NOT_BUILT)
    failed = ran = False
    # Every probe runs, because one that passes shows what a defect does not depend on.
    for c, ref_out in zip(cases, refs):
        name = c.get("name", "micro_case")
        print(f"run {name}", flush=True)
        problem = _karsi_problem(c, ref_out, candidate, purity_rule)
        if problem is None:
            print(f"ok {name}", flush=True)
            ran = True
            continue
        failed = True
        rule, text, started = problem
        ran = ran or started
        print(f"{rule}: {name}: {text}" if rule else f"{name}: {text}", file=sys.stderr, flush=True)
        print(f"failed {name}", flush=True)
        if not _karsi_device_works():
            ran = True  # only a kernel that runs breaks the device
            break  # the next probes would fail for this reason only
    sys.exit(0 if not failed else 1 if ran else KARSI_NOT_BUILT)
