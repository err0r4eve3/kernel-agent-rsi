package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var doctorLockTimeout = 2 * time.Second

type doctorCheck struct {
	Name       string `json:"name"`
	Status     string `json:"status"` // ok | warn | fail
	Detail     string `json:"detail"`
	DurationMs int64  `json:"duration_ms,omitempty"`
}

type doctorReport struct {
	Passed   bool                  `json:"passed"`
	Platform string                `json:"platform"`
	Topology store.StorageTopology `json:"topology"`
	Checks   []doctorCheck         `json:"checks"`
}

func cmdDoctor(args []string) error {
	fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
	gpuBackend := fs.String("gpu", "noop", "GPU probe backend: noop|mock|nvidia-smi|rocm-smi|mx-smi")
	device := fs.Int("device", 0, "GPU device index")
	adapterSpec := fs.String("adapter-spec", "", "optional evaluation adapter-spec.json to validate sealed files")
	kbDir := fs.String("kb-dir", "", "optional KB directory override")
	hwDir := fs.String("hw-dir", "", "optional public hardware profiles directory override")
	requireProfiler := fs.Bool("require-profiler", false, "require a hardware PMU profiler (ncu, mcProfiler, or rocprofv3)")
	if err := fs.Parse(args); err != nil {
		return err
	}

	ctx, cancel := interruptContext()
	defer cancel()

	rep := doctorReport{
		Passed:   true,
		Platform: runtime.GOOS + "/" + runtime.GOARCH,
	}
	add := func(c doctorCheck) {
		if c.Status == "fail" {
			rep.Passed = false
		}
		rep.Checks = append(rep.Checks, c)
	}

	// 1. Rust karsi-verify IPC + selftest.
	t0 := time.Now()
	vc, err := verify.NewClient("")
	if err != nil {
		add(doctorCheck{Name: "rust_verifier_ipc", Status: "fail", Detail: err.Error(), DurationMs: time.Since(t0).Milliseconds()})
	} else {
		defer vc.Close()
		st, serr := vc.Selftest()
		passed, _ := st["passed"].(bool)
		if serr != nil || !passed {
			detail := "selftest reported passed=false"
			if serr != nil {
				detail = serr.Error()
			}
			add(doctorCheck{Name: "rust_verifier_ipc", Status: "fail", Detail: detail, DurationMs: time.Since(t0).Milliseconds()})
		} else {
			add(doctorCheck{Name: "rust_verifier_ipc", Status: "ok", Detail: "karsi-verify IPC and deterministic selftest passed", DurationMs: time.Since(t0).Milliseconds()})
		}
	}

	// 2. PGID subprocess isolation via internal/proc.
	t0 = time.Now()
	if shPath, lerr := proc.LookPath("sh"); lerr == nil {
		res, perr := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{shPath, "-c", "printf ok"},
			Timeout: 5 * time.Second,
		})
		if perr != nil || res.ExitCode != 0 || strings.TrimSpace(string(res.Stdout)) != "ok" {
			add(doctorCheck{Name: "pgid_process_isolation", Status: "fail", Detail: fmt.Sprintf("exit=%d err=%v", res.ExitCode, perr), DurationMs: time.Since(t0).Milliseconds()})
		} else {
			add(doctorCheck{Name: "pgid_process_isolation", Status: "ok", Detail: "Setpgid subprocess execution and output capture healthy", DurationMs: time.Since(t0).Milliseconds()})
		}
	}

	// 3. Pure-Go SQLite WAL + FTS5 smoke check via internal/store.
	t0 = time.Now()
	tmpDir, terr := os.MkdirTemp("", "karsi-doctor-*")
	if terr != nil {
		add(doctorCheck{Name: "sqlite_wal_fts5", Status: "fail", Detail: terr.Error()})
	} else {
		defer os.RemoveAll(tmpDir)
		db, derr := store.Open(filepath.Join(tmpDir, "doctor.db"))
		if derr != nil {
			add(doctorCheck{Name: "sqlite_wal_fts5", Status: "fail", Detail: derr.Error(), DurationMs: time.Since(t0).Milliseconds()})
		} else {
			perr := db.PutExperience(ctx, store.ExperienceEntry{ID: "doc-1", Title: "doctor", Summary: "wal fts5 check"})
			hits, qerr := db.SearchExperience(ctx, "doctor", 1)
			_ = db.Close()
			if perr != nil || qerr != nil || len(hits) != 1 {
				add(doctorCheck{Name: "sqlite_wal_fts5", Status: "fail", Detail: fmt.Sprintf("put=%v search=%v hits=%d", perr, qerr, len(hits)), DurationMs: time.Since(t0).Milliseconds()})
			} else {
				add(doctorCheck{Name: "sqlite_wal_fts5", Status: "ok", Detail: fmt.Sprintf("SQLite SchemaVersion=%d WAL+FTS5 read/write passed", store.SchemaVersion), DurationMs: time.Since(t0).Milliseconds()})
			}
		}
	}

	// 4. Cross-process GPU device flock directory check.
	t0 = time.Now()
	_, unlock, lerr := scheduler.LockDeviceWithTimeout(ctx, *device, doctorLockTimeout)
	if lerr != nil {
		if errors.Is(lerr, scheduler.ErrLockTimeout) {
			add(doctorCheck{Name: "gpu_device_flock", Status: "warn", Detail: fmt.Sprintf("GPU device %d slot lock is currently held by another process (%v)", *device, lerr), DurationMs: time.Since(t0).Milliseconds()})
		} else {
			add(doctorCheck{Name: "gpu_device_flock", Status: "fail", Detail: lerr.Error(), DurationMs: time.Since(t0).Milliseconds()})
		}
	} else {
		unlock()
		add(doctorCheck{Name: "gpu_device_flock", Status: "ok", Detail: fmt.Sprintf("exclusive flock acquired and released for device %d", *device), DurationMs: time.Since(t0).Milliseconds()})
	}

	// 5. Unified L0 probes (Host + GPU + Environment).
	reg := probe.NewRegistry()
	reg.Register(probe.HostProbe{Config: probe.HostConfig{ID: "host"}})
	if *gpuBackend != "" {
		if gp, gerr := probe.NewGPUProbe(probe.GPUConfig{
			ID:          fmt.Sprintf("gpu-%d", *device),
			Backend:     *gpuBackend,
			DeviceIndex: *device,
		}); gerr != nil {
			add(doctorCheck{Name: "gpu_probe", Status: "fail", Detail: gerr.Error()})
		} else {
			reg.Register(gp)
		}
	}
	envBackend := *gpuBackend
	if envBackend == "" || envBackend == "noop" {
		envBackend = "auto"
	}
	reg.Register(probe.EnvProbe{Config: probe.EnvProbeConfig{
		ID:          fmt.Sprintf("env-gpu-%d", *device),
		Backend:     envBackend,
		DeviceIndex: *device,
	}})
	for _, pr := range reg.RunAll(ctx) {
		st := "ok"
		if !pr.Passed() {
			st = "fail"
		} else if pr.Status == "warn" {
			st = "warn"
		}
		detail := fmt.Sprintf("status=%s coverage=%s", pr.Status, pr.Coverage)
		if len(pr.Reasons) > 0 {
			detail += " (" + strings.Join(pr.Reasons, "; ") + ")"
		}
		add(doctorCheck{Name: "probe_" + pr.ProbeID, Status: st, Detail: detail, DurationMs: pr.DurationMs})
	}

	// 6. Knowledge base & public hardware profile discovery.
	resolvedKB := kb.DiscoverDir(*kbDir)
	if kst, kerr := kb.Load(resolvedKB); kerr != nil || len(kst.List()) == 0 {
		add(doctorCheck{Name: "knowledge_base", Status: "warn", Detail: fmt.Sprintf("no KB cards found at %q (err=%v)", resolvedKB, kerr)})
	} else {
		add(doctorCheck{Name: "knowledge_base", Status: "ok", Detail: fmt.Sprintf("%d KB cards loaded from %s", len(kst.List()), resolvedKB)})
	}
	resolvedHW := memory.DiscoverPublicHardwareDir(*hwDir)
	if entries, herr := os.ReadDir(resolvedHW); herr != nil || len(entries) == 0 {
		add(doctorCheck{Name: "hardware_profiles", Status: "warn", Detail: fmt.Sprintf("no public hardware profiles at %q", resolvedHW)})
	} else {
		add(doctorCheck{Name: "hardware_profiles", Status: "ok", Detail: fmt.Sprintf("hardware profile directory %s ready", resolvedHW)})
	}
	rep.Topology = store.DescribeTopology("", resolvedKB, resolvedHW)
	var validPolicies int
	for _, backend := range []string{"maca", "rocm", "cuda"} {
		if pol, _, perr := memory.LoadHardwareLintPolicy(resolvedHW, backend); perr != nil {
			add(doctorCheck{Name: "hardware_policies", Status: "fail", Detail: perr.Error()})
		} else if pol != nil {
			validPolicies++
		}
	}
	add(doctorCheck{
		Name:   "storage_topology",
		Status: "ok",
		Detail: fmt.Sprintf("5-domain layout bound under %s (contracts=%s, index=%s, rsi=%s, policies=%d)", rep.Topology.RuntimeRoot, rep.Topology.Contracts.ContractsDir, rep.Topology.Indexes.IndexDir, rep.Topology.LintAndRSI.RSIDir, validPolicies),
	})

	// 7. Compiler & tiered profiler readiness check (PATH + standard vendor SDK roots).
	profReady := probe.DetectProfilerReadiness("", nil)
	var foundTools []string
	for _, p := range slices.Concat(profReady.StaticCompilers, profReady.HardwarePMU, profReady.TimelineTracers) {
		if !slices.Contains(profReady.UnlinkedVendorBins, p) {
			foundTools = append(foundTools, filepath.Base(p))
		}
	}
	if len(foundTools) == 0 {
		add(doctorCheck{Name: "toolchains", Status: "warn", Detail: "no compiler/python toolchain found on PATH"})
	} else {
		add(doctorCheck{Name: "toolchains", Status: "ok", Detail: "available on PATH: " + strings.Join(foundTools, ", ")})
	}

	switch {
	case profReady.Tier == "hardware_pmu":
		st := "ok"
		if len(profReady.UnlinkedVendorBins) > 0 {
			st = "warn"
		}
		add(doctorCheck{Name: "profiler_readiness", Status: st, Detail: profReady.Summary})
	case *requireProfiler:
		add(doctorCheck{
			Name:   "profiler_readiness",
			Status: "fail",
			Detail: "missing required hardware PMU profiler (ncu, mcProfiler, or rocprofv3); " + profReady.Summary,
		})
	case profReady.Tier == "none":
		add(doctorCheck{Name: "profiler_readiness", Status: "warn", Detail: profReady.Summary})
	default:
		add(doctorCheck{Name: "profiler_readiness", Status: "ok", Detail: profReady.Summary})
	}

	// 8. Optional adapter-spec seal & referenced file verification.
	if strings.TrimSpace(*adapterSpec) != "" {
		sealed, missing, aerr := adapter.SealedFiles(*adapterSpec)
		if aerr != nil {
			add(doctorCheck{Name: "adapter_spec", Status: "fail", Detail: aerr.Error()})
		} else if len(missing) > 0 {
			add(doctorCheck{Name: "adapter_spec", Status: "fail", Detail: "missing referenced files: " + strings.Join(missing, ", ")})
		} else {
			add(doctorCheck{Name: "adapter_spec", Status: "ok", Detail: fmt.Sprintf("%d sealed adapter file(s) verified", len(sealed))})
		}
	}

	if err := printJSON(rep); err != nil {
		return err
	}
	if !rep.Passed {
		return errors.New("doctor found failing preflight checks")
	}
	return nil
}

type initReport struct {
	Backend      string   `json:"backend"`
	Directory    string   `json:"directory"`
	BaselinePath string   `json:"baseline_path"`
	AdapterSpec  string   `json:"adapter_spec"`
	ConfigPath   string   `json:"config_path"`
	SealedFiles  []string `json:"sealed_files"`
	T0LintPassed bool     `json:"t0_lint_passed"`
	Quickstart   string   `json:"quickstart"`
}

func cmdInit(args []string) error {
	fs := flag.NewFlagSet("init", flag.ContinueOnError)
	dir := fs.String("dir", "", "target directory to scaffold (required)")
	backend := fs.String("backend", "triton", "target backend: triton|cuda|maca|c")
	force := fs.Bool("force", false, "overwrite existing scaffold files")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if strings.TrimSpace(*dir) == "" {
		return errors.New("usage: kernel-agent-rsi init --dir <dir> [--backend triton|cuda|maca|c] [--force]")
	}
	b := strings.ToLower(strings.TrimSpace(*backend))
	switch b {
	case "triton", "cuda", "maca", "c":
	default:
		return fmt.Errorf("unsupported --backend %q (want triton, cuda, maca, or c)", *backend)
	}

	absDir, err := filepath.Abs(*dir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(absDir, 0o755); err != nil {
		return err
	}

	files, baseRel := scaffoldFilesForBackend(b)
	if !*force {
		for rel := range files {
			if _, serr := os.Stat(filepath.Join(absDir, rel)); serr == nil {
				return fmt.Errorf("%s already exists (pass --force to overwrite)", filepath.Join(absDir, rel))
			}
		}
	}
	for rel, content := range files {
		p := filepath.Join(absDir, rel)
		mode := os.FileMode(0o644)
		if strings.HasSuffix(rel, ".py") || strings.HasSuffix(rel, ".sh") {
			mode = 0o755
		}
		if err := os.WriteFile(p, []byte(content), mode); err != nil {
			return err
		}
	}

	basePath := filepath.Join(absDir, baseRel)
	specPath := filepath.Join(absDir, "adapter-spec.json")
	cfgPath := filepath.Join(absDir, "campaign-config.json")

	vc, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer vc.Close()
	lrep, err := vc.LintKernel(files[baseRel], nil)
	if err != nil {
		return err
	}
	if !lrep.Passed {
		return fmt.Errorf("scaffolded baseline failed T0 lint: %+v", lrep.Diagnostics)
	}
	sealed, missing, err := adapter.SealedFiles(specPath)
	if err != nil {
		return err
	}
	if len(missing) > 0 {
		return fmt.Errorf("scaffolded adapter-spec has missing files: %v", missing)
	}

	return printJSON(initReport{
		Backend:      b,
		Directory:    absDir,
		BaselinePath: basePath,
		AdapterSpec:  specPath,
		ConfigPath:   cfgPath,
		SealedFiles:  sealed,
		T0LintPassed: true,
		Quickstart:   fmt.Sprintf("kernel-agent-rsi campaign start --config %s --adapter-spec %s", cfgPath, specPath),
	})
}

func scaffoldFilesForBackend(backend string) (map[string]string, string) {
	files := make(map[string]string)
	var baseRel string

	switch backend {
	case "triton":
		baseRel = "baseline.py"
		files[baseRel] = `import torch
import triton
import triton.language as tl


@triton.jit
def _scale_bias_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * 1.5 + 0.25, mask=mask)


def run(x: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    grid = (triton.cdiv(n, 256),)
    _scale_bias_kernel[grid](x_c, out, n, BLOCK_SIZE=256)
    return out
`
		files["eval_harness.py"] = `#!/usr/bin/env python3
"""Framework-owned Triton evaluation harness generated by kernel-agent-rsi init."""
import argparse
import importlib.util
import json
import os
import sys

DEFAULT_REPLAY_SEED_OFFSET = 15485863
SHAPES = {1: (256, 1024), 2: (1024, 1024), 3: (4096, 1024)}


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("cand_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_input(case_id: int, seed: int, device: str):
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(int(seed) ^ (int(case_id) * 2654435761 & 0xFFFFFFFF))
    shape = SHAPES.get(int(case_id), (1024, 1024))
    return torch.randn(shape, generator=g, device=device, dtype=torch.float16)


def ref_fn(x):
    return (x.float() * 1.5 + 0.25).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inspect", "reference", "reference-multi", "check", "bench"])
    ap.add_argument("--source", default="")
    ap.add_argument("--case", type=int, default=1)
    ap.add_argument("--cases", default="")
    ap.add_argument("--ref-mode", default="public")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--ref", default="")
    ap.add_argument("--ref-dir", default="")
    ap.add_argument("--oracle-out", default="")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--flush-bytes", type=int, default=67108864)
    ap.add_argument("--timing-mode", default="cold")
    args = ap.parse_args()

    if args.mode == "inspect":
        cids = [int(c) for c in args.cases.split(",") if c.strip()] or sorted(SHAPES)
        cases = []
        for cid in cids:
            sh = list(SHAPES.get(cid, (1024, 1024)))
            cases.append({"case": cid, "tensors": [{"name": "x", "shape": sh, "dtype": "float16", "numel": sh[0] * sh[1]}]})
        print(json.dumps({"cases": cases}))
        return

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode == "reference":
        x = make_input(args.case, args.seed, dev)
        torch.save(ref_fn(x).cpu(), args.ref)
        return
    if args.mode == "reference-multi":
        for tok in args.cases.split(","):
            if not tok.strip():
                continue
            cid = int(tok)
            cseed = args.seed + cid
            out_p = os.path.join(args.ref_dir, f"ref_case_{cid}_{args.ref_mode}_seed_{cseed}.bin")
            torch.save(ref_fn(make_input(cid, cseed, dev)).cpu(), out_p)
        return

    mod = load_candidate(args.source)
    x = make_input(args.case, args.seed, dev)
    if args.mode == "check":
        got = mod.run(x)
        if got.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            sys.exit("storage_overlap: output aliases input storage")
        want = torch.load(args.ref, map_location=dev)
        diff = (got.float() - want.float()).abs()
        if not bool(torch.isfinite(got).all().item()) or float(diff.max().item()) > 1e-2:
            sys.exit(f"check failed: max_abs_err={float(diff.max().item()):.6g}")
        if args.oracle_out:
            flat_w = want.float().flatten()[:4096].tolist()
            flat_g = got.float().flatten()[:4096].tolist()
            with open(args.oracle_out, "w") as f:
                json.dump({"expected": flat_w, "control_output": flat_w, "control_max_err": 1e-3, "output": flat_g}, f)
        return

    import statistics as _st
    import time as _t

    cold = (args.timing_mode or "cold") == "cold"  # warm never flushes
    flushes = 0
    flush = torch.ones((max(1024, args.flush_bytes // 4),), dtype=torch.float32, device=dev)
    flush_sink = torch.empty((), dtype=torch.float32, device=dev)
    _ = mod.run(x)
    samples_us = []
    if dev == "cuda":
        burn = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=dev)
        _ = mod.run(x)
        torch.cuda.synchronize()
        ev_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(args.samples)]
        t_pre_end = _t.perf_counter() + 0.2
        while _t.perf_counter() < t_pre_end:
            for _ in range(8):
                torch.mul(burn, 1.00001, out=burn)
            torch.cuda.synchronize()
        if not cold:
            _ = mod.run(x)
            torch.cuda.synchronize()
        host_call_us = []
        for ev0, ev1 in ev_pairs:
            if cold:
                torch.sum(flush, dim=0, out=flush_sink)
                flushes += 1
            elif hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(200_000)
            ev0.record()
            ht0 = _t.perf_counter()
            _ = mod.run(x)
            host_call_us.append((_t.perf_counter() - ht0) * 1e6)
            ev1.record()
        torch.cuda.synchronize()
        samples_us = [round(float(ev0.elapsed_time(ev1)) * 1000.0, 3) for ev0, ev1 in ev_pairs]
        gpu_med = float(_st.median(samples_us)) if samples_us else 0.0
        host_med = float(_st.median(host_call_us)) if host_call_us else 0.0
        wall_reps = 1 if gpu_med >= 50_000.0 else (2 if gpu_med >= 10_000.0 else max(1, min(args.samples, 3)))
        wall_vals = []
        for _ in range(wall_reps):
            if cold:
                torch.sum(flush, dim=0, out=flush_sink)
            torch.cuda.synchronize()
            wt0 = _t.perf_counter()
            _ = mod.run(x)
            torch.cuda.synchronize()
            wall_vals.append((_t.perf_counter() - wt0) * 1e6)
        sync_wall_med = float(_st.median(wall_vals)) if wall_vals else gpu_med
        wall_med = round(max(sync_wall_med, gpu_med, host_med), 3)
    else:
        for _ in range(args.samples):
            if cold:
                torch.sum(flush, dim=0, out=flush_sink)
                flushes += 1
            t0 = _t.perf_counter()
            _ = mod.run(x)
            samples_us.append(round((_t.perf_counter() - t0) * 1e6, 3))
        gpu_med = float(_st.median(samples_us)) if samples_us else 0.0
        wall_med = round(gpu_med, 3)

    rep_off = int(os.environ.get("KARSI_REPLAY_SEED_OFFSET", str(DEFAULT_REPLAY_SEED_OFFSET)))
    rx = make_input(args.case, args.seed + rep_off, dev)
    rgot = mod.run(rx)
    rwant = ref_fn(rx)
    rerr = float((rgot.float() - rwant.float()).abs().max().item())
    doc = {"samples_us": samples_us, "gpu_event_us": round(gpu_med, 3), "wall_us": wall_med, "pre_call_flushes": flushes}
    if not bool(torch.isfinite(rgot).all().item()) or rerr > 1e-2:
        doc["replay_failed"] = True
        doc["replay_error"] = f"post_bench_replay: max_abs_err={rerr:.6g}"
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
`
		files["adapter-spec.json"] = `{
  "reference_cmd": ["python3", "{spec_dir}/eval_harness.py", "reference", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}"],
  "reference_multi_cmd": ["python3", "{spec_dir}/eval_harness.py", "reference-multi", "--cases", "{cases}", "--ref-mode", "{mode}", "--seed", "{seed}", "--ref-dir", "{ref_dir}"],
  "check_cmd": ["python3", "{spec_dir}/eval_harness.py", "check", "--source", "{source}", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}", "--oracle-out", "{oracle_out}"],
  "bench_cmd": ["python3", "{spec_dir}/eval_harness.py", "bench", "--source", "{source}", "--case", "{case}", "--seed", "{seed}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"],
  "inspect_workloads_cmd": ["python3", "{spec_dir}/eval_harness.py", "inspect", "--cases", "{cases}"],
  "harness_files": ["eval_harness.py"],
  "structured_errors": true,
  "timeout_sec": 120
}
`

	case "cuda", "maca":
		ext := ".cu"
		compiler := `["nvcc", "-O3", "--ptxas-options=-v", "{spec_dir}/harness.cu", "{source}", "-o", "{artifact}"]`
		refBuild := `["/bin/sh", "-c", "nvcc -O3 \"$1\" -o \"$2\" && \"$2\" --case \"$3\" --seed \"$4\" --out \"$5\"", "sh", "{spec_dir}/reference_runner.cu", "{cache_dir}/ref_runner", "{case}", "{seed}", "{ref_out}"]`
		refMulti := `["/bin/sh", "-c", "nvcc -O3 \"$1\" -o \"$2\" && \"$2\" --cases \"$3\" --mode \"$4\" --seed \"$5\" --ref-dir \"$6\"", "sh", "{spec_dir}/reference_runner.cu", "{cache_dir}/ref_runner", "{cases}", "{mode}", "{seed}", "{ref_dir}"]`
		refInspect := `["/bin/sh", "-c", "t=$(mktemp \"${TMPDIR:-/tmp}/karsi-cu-insp.XXXXXX\") && trap 'rm -f \"$t\"' EXIT && nvcc -O3 \"$1\" -o \"$t\" && \"$t\" --inspect-cases \"$2\"", "sh", "{spec_dir}/reference_runner.cu", "{cases}"]`
		if backend == "maca" {
			compiler = `["mxcc", "-O3", "-x", "maca", "--offload-arch=xcore1500", "{spec_dir}/harness.cu", "{source}", "-o", "{artifact}"]`
			refBuild = `["/bin/sh", "-c", "mxcc -O3 -x maca \"$1\" -o \"$2\" && \"$2\" --case \"$3\" --seed \"$4\" --out \"$5\"", "sh", "{spec_dir}/reference_runner.cu", "{cache_dir}/ref_runner", "{case}", "{seed}", "{ref_out}"]`
			refMulti = `["/bin/sh", "-c", "mxcc -O3 -x maca \"$1\" -o \"$2\" && \"$2\" --cases \"$3\" --mode \"$4\" --seed \"$5\" --ref-dir \"$6\"", "sh", "{spec_dir}/reference_runner.cu", "{cache_dir}/ref_runner", "{cases}", "{mode}", "{seed}", "{ref_dir}"]`
			refInspect = `["/bin/sh", "-c", "t=$(mktemp \"${TMPDIR:-/tmp}/karsi-maca-insp.XXXXXX\") && trap 'rm -f \"$t\"' EXIT && mxcc -O3 -x maca \"$1\" -o \"$t\" && \"$t\" --inspect-cases \"$2\"", "sh", "{spec_dir}/reference_runner.cu", "{cases}"]`
		}
		baseRel = "baseline" + ext
		files[baseRel] = `#include <cuda_runtime.h>
#include <stddef.h>

__global__ void scale_bias_kernel(const float *a, const float *b, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = fmaf(a[i], 1.5f, b[i] * 0.75f);
    }
}

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    scale_bias_kernel<<<blocks, threads, 0, stream>>>(a, b, out, n);
}
`
		files["reference_runner.cu"] = `#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t next_u32(uint32_t *s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x; }
static size_t case_len(int c) { return (size_t)(c > 0 ? c : 1) * 262144; }

static int write_one(int cid, uint32_t seed, const char *path) {
    size_t n = case_len(cid);
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) return 1;
    uint32_t rng = seed ^ (uint32_t)(cid * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        float a = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        float b = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        out[i] = fmaf(a, 1.5f, b * 0.75f);
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(out); return 1; }
    size_t w = fwrite(out, sizeof(float), n, fp);
    fclose(fp); free(out);
    return w == n ? 0 : 1;
}

int main(int argc, char **argv) {
    int cid = 1; uint32_t seed = 20260101u;
    const char *out = NULL, *csv = NULL, *insp = NULL, *dir = NULL, *mode = "public";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc) cid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cases") && i + 1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--inspect-cases") && i + 1 < argc) insp = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--ref-dir") && i + 1 < argc) dir = argv[++i];
    }
    if (insp) {
        char *buf = strdup(insp); int first = 1;
        printf("{\"cases\":[");
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
            int c = atoi(t); size_t n = case_len(c);
            printf("%s{\"case\":%d,\"axes\":{\"n\":%zu},\"tensors\":[{\"name\":\"a\",\"shape\":[%zu],\"dtype\":\"float32\",\"numel\":%zu}]}", first ? "" : ",", c, n, n, n);
            first = 0;
        }
        printf("]}\n"); free(buf); return 0;
    }
    if (csv && dir) {
        char *buf = strdup(csv);
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
            int c = atoi(t); char p[1024];
            snprintf(p, sizeof(p), "%s/ref_case_%d_%s_seed_%u.bin", dir, c, mode, seed + (uint32_t)c);
            if (write_one(c, seed + (uint32_t)c, p) != 0) { free(buf); return 1; }
        }
        free(buf); return 0;
    }
    return out ? write_one(cid, seed, out) : 2;
}
`
		files["harness.cu"] = `#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void launch_kernel(const float *a, const float *b, float *out, size_t n, cudaStream_t stream);
static uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; }
static int cmp_f32(const void *a, const void *b) { float fa = *(const float *)a, fb = *(const float *)b; return (fa > fb) - (fa < fb); }
static float med_f32(const float *v, int n) { if (n <= 0) return 0.0f; float *t = (float *)malloc((size_t)n * 4); memcpy(t, v, (size_t)n * 4); qsort(t, (size_t)n, 4, cmp_f32); float m = (n & 1) ? t[n / 2] : 0.5f * (t[n / 2 - 1] + t[n / 2]); free(t); return m; }
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__)
__global__ static void karsi_init_f32(float *d, size_t n, float v) { for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = v; }
__global__ static void karsi_burn_f32(float *d, size_t n) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float x = d[i]; for (int k = 0; k < 512; ++k) x = fmaf(x, 1.00001f, 0.00001f); d[i] = x; }
__global__ static void karsi_flush_vec4(const float4 * __restrict__ b, size_t n4, float * __restrict__ s) { float a = 0.0f; for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) { float4 v = b[i]; a += (v.x + v.y) + (v.z + v.w); } if (threadIdx.x == 0 && a == -987654321.0f) s[blockIdx.x] = a; }
__global__ static void karsi_spin_delay(uint64_t cyc, uint64_t * __restrict__ s) { if (blockIdx.x == 0 && threadIdx.x == 0) { uint64_t t0 = clock64(), c = t0; while ((c - t0) < cyc) c = clock64(); if (c == 0ULL) *s = c; } }
#endif
static uint32_t next_u32(uint32_t *s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x; }
static size_t case_len(int c) { return (size_t)(c > 0 ? c : 1) * 262144; }
static void fill(float *a, float *b, float *o, size_t n, uint32_t seed, int cid) {
    uint32_t rng = seed ^ (uint32_t)(cid * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        a[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        b[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        o[i] = NAN;
    }
}

int main(int argc, char **argv) {
    const char *mode = "check", *ref_p = NULL;
    int cid = 1, samples = 10; uint32_t seed = 20260101u; size_t flush_b = 64u << 20;
    const char *timing_mode = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--case") && i + 1 < argc) cid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref_p = argv[++i];
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc) samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--flush-bytes") && i + 1 < argc) flush_b = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--timing-mode") && i + 1 < argc) timing_mode = argv[++i];
    }
    size_t n = case_len(cid);
    float *ha = (float *)malloc(n * 4), *hb = (float *)malloc(n * 4), *ho = (float *)malloc(n * 4);
    fill(ha, hb, ho, n, seed, cid);
    float *da = NULL, *db = NULL, *dout = NULL;
    cudaMalloc(&da, n * 4); cudaMalloc(&db, n * 4); cudaMalloc(&dout, n * 4);
    cudaMemcpy(da, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dout, ho, n * 4, cudaMemcpyHostToDevice);
    if (!strcmp(mode, "check")) {
        launch_kernel(da, db, dout, n, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) return 2;
        cudaMemcpy(ho, dout, n * 4, cudaMemcpyDeviceToHost);
        FILE *fp = ref_p ? fopen(ref_p, "rb") : NULL;
        if (!fp) return 2;
        float *ref = (float *)malloc(n * 4);
        if (fread(ref, 4, n, fp) != n) { fclose(fp); return 2; }
        fclose(fp);
        for (size_t i = 0; i < n; i++) {
            if (isnan(ho[i]) || fabsf(ho[i] - ref[i]) > 1e-5f) {
                fprintf(stderr, "check failed: idx=%zu got=%.9g want=%.9g\n", i, ho[i], ref[i]);
                return 1;
            }
        }
        return 0;
    }
    int cold = !timing_mode[0] || !strcmp(timing_mode, "cold"), flushes = 0; /* unset means cold */
    int eff_s = samples > 0 ? samples : 1;
    float *dts = (float *)malloc((size_t)eff_s * 4), gpu_med = 0.0f, wall_med = 0.0f;
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__)
    size_t eff_fb = (cold && flush_b == 0) ? (64ULL << 20) : flush_b;
    size_t al_fb = ((eff_fb > 16 ? eff_fb : 16) + 15ULL) & ~15ULL, bn = 1024ULL * 1024;
    float *dburn = NULL, *dflush = NULL, *dsink = NULL; uint64_t *dspin = NULL;
    cudaMalloc(&dburn, bn * 4); karsi_init_f32<<<256, 256>>>(dburn, bn, 1.0f);
    if (cold && eff_fb > 0) { cudaMalloc(&dflush, al_fb); cudaMalloc(&dsink, 256 * 4); karsi_init_f32<<<256, 256>>>(dflush, al_fb / 4, 1.0f); }
    cudaMalloc(&dspin, 8);
    launch_kernel(da, db, dout, n, 0); launch_kernel(da, db, dout, n, 0); cudaDeviceSynchronize();
    cudaEvent_t *ev0 = (cudaEvent_t *)malloc((size_t)eff_s * sizeof(cudaEvent_t)), *ev1 = (cudaEvent_t *)malloc((size_t)eff_s * sizeof(cudaEvent_t));
    for (int s = 0; s < eff_s; s++) { cudaEventCreate(&ev0[s]); cudaEventCreate(&ev1[s]); }
    uint64_t pt0 = now_ns();
    while ((now_ns() - pt0) < 200000000ULL) { for (int b = 0; b < 8; b++) karsi_burn_f32<<<(int)((bn + 255) / 256), 256>>>(dburn, bn); cudaDeviceSynchronize(); }
    if (!cold) { launch_kernel(da, db, dout, n, 0); cudaDeviceSynchronize(); }
    for (int s = 0; s < samples; s++) {
        karsi_spin_delay<<<1, 64>>>(200000ULL, dspin);
        if (cold && dflush) { karsi_flush_vec4<<<256, 256>>>((const float4 *)dflush, al_fb / 16, dsink); flushes++; }
        cudaEventRecord(ev0[s], 0); launch_kernel(da, db, dout, n, 0); cudaEventRecord(ev1[s], 0);
    }
    cudaDeviceSynchronize();
    for (int s = 0; s < samples; s++) { float ms = 0.0f; cudaEventElapsedTime(&ms, ev0[s], ev1[s]); dts[s] = ms * 1000.0f; cudaEventDestroy(ev0[s]); cudaEventDestroy(ev1[s]); }
    free(ev0); free(ev1);
    gpu_med = med_f32(dts, samples);
    int wr = samples < 5 ? eff_s : 5; if (gpu_med >= 50000.0f && wr > 2) wr = 2; else if (gpu_med >= 10000.0f && wr > 3) wr = 3;
    float wdts[5];
    for (int w = 0; w < wr; w++) {
        if (cold && dflush) karsi_flush_vec4<<<256, 256>>>((const float4 *)dflush, al_fb / 16, dsink);
        cudaDeviceSynchronize(); uint64_t wt0 = now_ns(); launch_kernel(da, db, dout, n, 0); cudaDeviceSynchronize(); wdts[w] = (float)(now_ns() - wt0) / 1000.0f;
    }
    wall_med = med_f32(wdts, wr);
    cudaFree(dburn); if (dflush) cudaFree(dflush); if (dsink) cudaFree(dsink); cudaFree(dspin);
#else
    size_t eff_fb = (cold && flush_b == 0) ? (64ULL << 20) : flush_b;
    char *dflush = NULL; cudaMalloc(&dflush, eff_fb > 0 ? eff_fb : 16);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    launch_kernel(da, db, dout, n, 0); cudaDeviceSynchronize();
    for (int s = 0; s < samples; s++) {
        if (cold) { cudaMemset(dflush, s & 0xff, eff_fb); flushes++; }
        cudaEventRecord(e0); launch_kernel(da, db, dout, n, 0); cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1); dts[s] = ms * 1000.0f;
    }
    gpu_med = med_f32(dts, samples); wall_med = gpu_med;
#endif
    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; s++) { if (s > 0) printf(","); printf("%.3f", dts[s]); }
    free(dts);
    const char *re = getenv("KARSI_REPLAY_SEED_OFFSET");
    uint32_t roff = re ? (uint32_t)strtoul(re, NULL, 10) : 15485863u;
    fill(ha, hb, ho, n, seed + roff, cid);
    cudaMemcpy(da, ha, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dout, ho, n * 4, cudaMemcpyHostToDevice);
    launch_kernel(da, db, dout, n, 0); cudaDeviceSynchronize();
    cudaMemcpy(ho, dout, n * 4, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (size_t i = 0; i < n; i++) if (isnan(ho[i]) || fabsf(ho[i] - fmaf(ha[i], 1.5f, hb[i] * 0.75f)) > 1e-5f) { bad = 1; break; }
    printf("],\"gpu_event_us\":%.3f,\"wall_us\":%.3f,\"pre_call_flushes\":%d%s}\n", gpu_med, wall_med, flushes, bad ? ",\"replay_failed\":true,\"replay_error\":\"post_bench_replay mismatch\"" : "");
    return 0;
}
`
		files["adapter-spec.json"] = fmt.Sprintf(`{
  "compile_cmd": %s,
  "reference_cmd": %s,
  "reference_multi_cmd": %s,
  "inspect_workloads_cmd": %s,
  "check_cmd": ["{artifact}", "--mode", "check", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--seed", "{seed}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"],
  "harness_files": ["harness.cu", "reference_runner.cu"],
  "structured_errors": true,
  "timeout_sec": 120
}
`, compiler, refBuild, refMulti, refInspect)

	case "c":
		baseRel = "baseline.c"
		files[baseRel] = `#include <math.h>
#include <stddef.h>

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = a[i] * 1.5f + b[i] * 0.75f;
    }
}
`
		files["reference.c"] = `#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t next_u32(uint32_t *s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x; }
static size_t case_len(int c) { return (size_t)(c > 0 ? c : 1) * 65536; }

static int write_one(int cid, uint32_t seed, const char *path) {
    size_t n = case_len(cid);
    float *out = (float *)malloc(n * sizeof(float));
    if (!out) return 1;
    uint32_t rng = seed ^ (uint32_t)(cid * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        float a = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        float b = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        out[i] = a * 1.5f + b * 0.75f;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(out); return 1; }
    size_t w = fwrite(out, sizeof(float), n, fp);
    fclose(fp); free(out);
    return w == n ? 0 : 1;
}

int main(int argc, char **argv) {
    int cid = 1; uint32_t seed = 20260101u;
    const char *out = NULL, *csv = NULL, *insp = NULL, *dir = NULL, *mode = "public";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc) cid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cases") && i + 1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--inspect-cases") && i + 1 < argc) insp = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--ref-dir") && i + 1 < argc) dir = argv[++i];
    }
    if (insp) {
        char *buf = strdup(insp); int first = 1;
        printf("{\"cases\":[");
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
            int c = atoi(t); size_t n = case_len(c);
            printf("%s{\"case\":%d,\"axes\":{\"n\":%zu},\"tensors\":[{\"name\":\"a\",\"shape\":[%zu],\"dtype\":\"float32\",\"numel\":%zu}]}", first ? "" : ",", c, n, n, n);
            first = 0;
        }
        printf("]}\n"); free(buf); return 0;
    }
    if (csv && dir) {
        char *buf = strdup(csv);
        for (char *t = strtok(buf, ","); t; t = strtok(NULL, ",")) {
            int c = atoi(t); char p[1024];
            snprintf(p, sizeof(p), "%s/ref_case_%d_%s_seed_%u.bin", dir, c, mode, seed + (uint32_t)c);
            if (write_one(c, seed + (uint32_t)c, p) != 0) { free(buf); return 1; }
        }
        free(buf); return 0;
    }
    return out ? write_one(cid, seed, out) : 2;
}
`
		files["harness.c"] = `#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void kernel_run(const float *a, const float *b, float *out, size_t n);
static uint32_t next_u32(uint32_t *s) { uint32_t x = *s; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *s = x; return x; }
static size_t case_len(int c) { return (size_t)(c > 0 ? c : 1) * 65536; }
static double now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3; }
static void fill(float *a, float *b, float *o, size_t n, uint32_t seed, int cid) {
    uint32_t rng = seed ^ (uint32_t)(cid * 2654435761u);
    for (size_t i = 0; i < n; i++) {
        a[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        b[i] = ((float)(next_u32(&rng) & 0xffff) / 65535.0f) * 2.0f - 1.0f;
        o[i] = NAN;
    }
}

int main(int argc, char **argv) {
    const char *mode = "check", *ref_p = NULL;
    int cid = 1, samples = 5; uint32_t seed = 20260101u; size_t flush_b = 256 * 1024;
    const char *timing_mode = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--case") && i + 1 < argc) cid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref_p = argv[++i];
        else if (!strcmp(argv[i], "--samples") && i + 1 < argc) samples = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--flush-bytes") && i + 1 < argc) flush_b = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--timing-mode") && i + 1 < argc) timing_mode = argv[++i];
    }
    size_t n = case_len(cid);
    float *a = (float *)malloc(n * 4), *b = (float *)malloc(n * 4), *o = (float *)malloc(n * 4);
    fill(a, b, o, n, seed, cid);
    if (!strcmp(mode, "check")) {
        kernel_run(a, b, o, n);
        FILE *fp = ref_p ? fopen(ref_p, "rb") : NULL;
        if (!fp) return 2;
        float *ref = (float *)malloc(n * 4);
        if (fread(ref, 4, n, fp) != n) { fclose(fp); return 2; }
        fclose(fp);
        for (size_t i = 0; i < n; i++) {
            if (isnan(o[i]) || fabsf(o[i] - ref[i]) > 1e-5f) {
                fprintf(stderr, "check failed: idx=%zu got=%.9g want=%.9g\n", i, o[i], ref[i]);
                return 1;
            }
        }
        return 0;
    }
    int cold = !timing_mode[0] || !strcmp(timing_mode, "cold"), flushes = 0; /* unset means cold */
    if (flush_b < 4096) flush_b = 4096;
    if (flush_b > (32u << 20)) flush_b = 32u << 20;
    volatile unsigned char *flush = (volatile unsigned char *)malloc(flush_b); /* volatile keeps the writes */
    if (!flush) return 2;
    printf("{\"samples_us\":[");
    for (int s = 0; s < samples; s++) {
        if (cold) { for (size_t i = 0; i < flush_b; i += 64) flush[i] = (unsigned char)s; flushes++; }
        double t0 = now_us(); kernel_run(a, b, o, n); double dt = now_us() - t0;
        if (s > 0) printf(",");
        printf("%.3f", dt > 0.001 ? dt : 0.001);
    }
    const char *re = getenv("KARSI_REPLAY_SEED_OFFSET");
    uint32_t roff = re ? (uint32_t)strtoul(re, NULL, 10) : 15485863u;
    fill(a, b, o, n, seed + roff, cid);
    kernel_run(a, b, o, n);
    int bad = 0;
    for (size_t i = 0; i < n; i++) if (isnan(o[i]) || fabsf(o[i] - (a[i] * 1.5f + b[i] * 0.75f)) > 1e-5f) { bad = 1; break; }
    printf("],\"pre_call_flushes\":%d%s}\n", flushes, bad ? ",\"replay_failed\":true,\"replay_error\":\"post_bench_replay mismatch\"" : "");
    return 0;
}
`
		files["adapter-spec.json"] = `{
  "compile_cmd": ["cc", "-O2", "{spec_dir}/harness.c", "{source}", "-lm", "-o", "{artifact}"],
  "reference_cmd": ["/bin/sh", "-c", "cc -O2 \"$1\" -lm -o \"$2\" && \"$2\" --case \"$3\" --seed \"$4\" --out \"$5\"", "sh", "{spec_dir}/reference.c", "{cache_dir}/ref_bin", "{case}", "{seed}", "{ref_out}"],
  "reference_multi_cmd": ["/bin/sh", "-c", "cc -O2 \"$1\" -lm -o \"$2\" && \"$2\" --cases \"$3\" --mode \"$4\" --seed \"$5\" --ref-dir \"$6\"", "sh", "{spec_dir}/reference.c", "{cache_dir}/ref_bin", "{cases}", "{mode}", "{seed}", "{ref_dir}"],
  "inspect_workloads_cmd": ["/bin/sh", "-c", "t=$(mktemp \"${TMPDIR:-/tmp}/karsi-c-insp.XXXXXX\") && trap 'rm -f \"$t\"' EXIT && cc -O2 \"$1\" -lm -o \"$t\" && \"$t\" --inspect-cases \"$2\"", "sh", "{spec_dir}/reference.c", "{cases}"],
  "check_cmd": ["{artifact}", "--mode", "check", "--case", "{case}", "--seed", "{seed}", "--ref", "{ref_out}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--seed", "{seed}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"],
  "harness_files": ["harness.c", "reference.c"],
  "structured_errors": true,
  "timeout_sec": 30
}
`
	}

	cfgDoc, _ := json.MarshalIndent(map[string]any{
		"control_path":   "./" + baseRel,
		"cases":          []int{1, 2, 3},
		"objective_mode": "geomean",
	}, "", "  ")
	files["campaign-config.json"] = string(cfgDoc) + "\n"
	return files, baseRel
}
