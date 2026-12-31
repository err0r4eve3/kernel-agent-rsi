package profiler

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// DefaultLiveProfileTimeout bounds single-pass live vendor profiler captures so hung RPC/PMU
// subprocesses (e.g., mcTracer inside isolated containers) cannot stall a campaign.
const DefaultLiveProfileTimeout = 45 * time.Second

// DefaultMcProfilerLiveTimeout bounds official multi-pass mcProfiler PMU captures (typically
// 4–9 replay batches + report generation, ~60–110s on XCORE hardware).
const DefaultMcProfilerLiveTimeout = 180 * time.Second

func formatCmdFailure(prefix string, err error, stdout, stderr []byte) error {
	errStr := strings.TrimSpace(string(stderr))
	outStr := strings.TrimSpace(string(stdout))
	if len(errStr) > 600 {
		errStr = verify.ClipHead(errStr, 600) + "..."
	}
	if len(outStr) > 600 {
		outStr = verify.ClipHead(outStr, 600) + "..."
	}
	return fmt.Errorf("%s: %w (stderr=%s, stdout=%s)", prefix, err, errStr, outStr)
}

func withEnvKV(env []string, key, val string) []string {
	prefix := key + "="
	out := make([]string, 0, len(env)+1)
	for _, kv := range env {
		if !strings.HasPrefix(kv, prefix) {
			out = append(out, kv)
		}
	}
	return append(out, prefix+val)
}

func commandSupportsCUDAProfilerRange(cmd []string) bool {
	for _, a := range cmd {
		if strings.Contains(a, "karsi_official_adapter.py") || strings.Contains(a, "fi_harness.py") {
			return true
		}
	}
	return false
}

func (cfg RunConfig) runIsolated(ctx context.Context, dir string, argv []string) (stdout, stderr []byte, err error) {
	res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: argv, Dir: dir, Env: cfg.Env})
	return res.Stdout, res.Stderr, err
}

func parseOffline(backend, path string) (RawProfile, error) {
	if backend == BackendMcProfiler || backend == BackendMcTracer {
		return ParseMcProfilerPath(path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return RawProfile{}, err
	}
	switch backend {
	case BackendNCU:
		return ParseNCUCSV(raw)
	case BackendNSys:
		return ParseNSysCSV(raw)
	case BackendRocprofV3:
		return ParseRocprofCSV(raw)
	case BackendCustom:
		return parseCustomProfileJSON(raw, "parse custom profile JSON")
	default:
		return RawProfile{}, fmt.Errorf("unsupported profiler backend %q (expected ncu, nsys, mcprofiler, mctracer, rocprofv3, custom)", backend)
	}
}

func parseCustomProfileJSON(raw []byte, errCtx string) (RawProfile, error) {
	var prof RawProfile
	if err := json.Unmarshal(bytes.TrimSpace(raw), &prof); err != nil {
		return RawProfile{}, fmt.Errorf("%s: %w", errCtx, err)
	}
	if prof.Backend == "" {
		prof.Backend = BackendCustom
	}
	prof.RawBytes = raw
	return prof, nil
}

func withCUDARange(cfg RunConfig, useRange bool) RunConfig {
	cfg.CaptureRange = useRange
	v := "0"
	if useRange {
		v = "1"
	}
	cfg.Env = withEnvKV(cfg.Env, "KARSI_CUDA_PROFILER_RANGE", v)
	return cfg
}

type scheduledProfileScope struct {
	sched        *scheduler.Scheduler
	campaignID   string
	preflightIDs []string
}

type scheduledProfileScopeKey struct{}

// WithScheduler attaches a Store-backed Scheduler, campaign ID, and preflight probe IDs to ctx
// so live profiler captures (Run and RunCascade) persist scheduler_jobs receipts and non-zero
// GPU lock-wait spans when contended.
func WithScheduler(ctx context.Context, sched *scheduler.Scheduler, campaignID string, preflightIDs ...string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, scheduledProfileScopeKey{}, scheduledProfileScope{
		sched:        sched,
		campaignID:   campaignID,
		preflightIDs: preflightIDs,
	})
}

func captureLive(cfg RunConfig) (RawProfile, error) {
	parentCtx := cfg.Ctx
	if parentCtx == nil {
		parentCtx = context.Background()
	}
	scope, _ := parentCtx.Value(scheduledProfileScopeKey{}).(scheduledProfileScope)
	pReg := probe.NewRegistry()
	preflight := append([]string(nil), scope.preflightIDs...)
	if cfg.HostGuard != nil && (cfg.HostGuard.MinFreeMemMB > 0 || cfg.HostGuard.MaxRunnableProcs > 0) {
		reg := pReg
		if scope.sched != nil && scope.sched.Probes != nil {
			reg = scope.sched.Probes
		}
		reg.Register(probe.HostProbe{Config: probe.HostConfig{
			ID:               "host",
			MinFreeMemMB:     cfg.HostGuard.MinFreeMemMB,
			MaxRunnableProcs: cfg.HostGuard.MaxRunnableProcs,
		}})
		if !slices.Contains(preflight, "host") {
			preflight = append(preflight, "host")
		}
	}
	effSched := scope.sched
	if effSched == nil {
		effSched = scheduler.New(pReg, nil)
	}
	waitPrefix := ""
	if effSched.Store != nil && scope.campaignID != "" {
		waitPrefix = fmt.Sprintf("profile-lock-%s-%d", scope.campaignID, time.Now().UTC().UnixNano())
	}
	var out RawProfile
	_, serr := effSched.Submit(parentCtx, scheduler.WorkItem{
		CampaignID:     scope.campaignID,
		Kind:           scheduler.ResourceProfile,
		Slot:           scheduler.SlotForDevice(cfg.DeviceIndex),
		LockWaitPrefix: waitPrefix,
		Preflight:      preflight,
		Execute: func(lockedCtx context.Context) error {
			lcfg := cfg
			lcfg.Ctx = lockedCtx
			lcfg.Env = append(append([]string(nil), cfg.Env...), proc.HeldSlotsEnv(lockedCtx)...)
			var err error
			out, err = captureLiveLocked(lcfg)
			return err
		},
	})
	if serr != nil {
		if scheduler.IsPreflightError(serr) {
			return RawProfile{}, fmt.Errorf("host guard blocked profiler run: %w", serr)
		}
		return RawProfile{}, serr
	}
	return out, nil
}

func captureLiveLocked(cfg RunConfig) (RawProfile, error) {
	timeout := time.Duration(cfg.TimeoutSec) * time.Second
	if timeout <= 0 {
		if strings.EqualFold(strings.TrimSpace(cfg.Backend), BackendMcProfiler) {
			timeout = DefaultMcProfilerLiveTimeout
		} else {
			timeout = DefaultLiveProfileTimeout
		}
	}
	outDir, err := os.MkdirTemp("", "karsi-prof-*")
	if err != nil {
		return RawProfile{}, err
	}
	defer os.RemoveAll(outDir)

	parent := cfg.Ctx
	if parent == nil {
		parent = context.Background()
	}
	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()

	cfg.Env = withEnvKV(cfg.Env, "KARSI_VENDOR_PROFILER_ACTIVE", "1")
	autoRange := (cfg.Backend == BackendNCU || cfg.Backend == BackendNSys) && !cfg.CaptureRange && commandSupportsCUDAProfilerRange(cfg.Command)
	if autoRange {
		cfg.CaptureRange = true
	}

	switch cfg.Backend {
	case BackendNCU:
		runNCU := func(useRange bool) (RawProfile, error) {
			rc := withCUDARange(cfg, useRange)
			argv := BuildNCUCommand(rc)
			stdout, stderr, err := rc.runIsolated(ctx, "", argv)
			if err != nil {
				return RawProfile{}, formatCmdFailure("ncu failed", err, stdout, stderr)
			}
			return ParseNCUCSV(stdout)
		}
		prof, nerr := runNCU(cfg.CaptureRange)
		if autoRange && (nerr != nil || len(prof.Kernels) == 0) {
			return runNCU(false)
		}
		return prof, nerr

	case BackendNSys:
		runNSys := func(useRange bool) (RawProfile, error) {
			rc := withCUDARange(cfg, useRange)
			prefix := filepath.Join(outDir, "capture")
			if !useRange {
				prefix = filepath.Join(outDir, "capture_full")
			}
			profArgv := BuildNSysProfileCommand(rc, prefix)
			if stdout, stderr, err := rc.runIsolated(ctx, "", profArgv); err != nil {
				return RawProfile{}, formatCmdFailure("nsys profile failed", err, stdout, stderr)
			}
			repPath := prefix + ".nsys-rep"
			statsArgv := BuildNSysStatsCommand(rc, repPath)
			stdout, stderr, err := rc.runIsolated(ctx, "", statsArgv)
			if err != nil {
				return RawProfile{}, formatCmdFailure("nsys stats failed", err, stdout, stderr)
			}
			return ParseNSysCSV(stdout)
		}
		prof, serr := runNSys(cfg.CaptureRange)
		if autoRange && (serr != nil || len(prof.Kernels) == 0) {
			return runNSys(false)
		}
		return prof, serr

	case BackendMcProfiler:
		resolvedBin, installDir := resolveMcProfilerInstallDir(cfg.ProfilerBin)
		runCfg := cfg
		if resolvedBin != "" {
			runCfg.ProfilerBin = resolvedBin
		}
		workDir := cfg.WorkDir
		if workDir == "" && installDir != "" {
			workDir = installDir
		}
		serverPort, stopServer := maybeStartEphemeralMcProfilerServer(ctx, workDir, runCfg.Env)
		defer stopServer()

		argv := buildMcProfilerCommandWithPort(runCfg, outDir, serverPort)
		stdout, stderr, err := runCfg.runIsolated(ctx, workDir, argv)
		if err != nil {
			return RawProfile{}, formatCmdFailure("mcprofiler failed", err, stdout, stderr)
		}
		applyTargetName := func(prof RawProfile) RawProfile {
			if cfg.KernelName != "" && len(prof.Kernels) == 1 &&
				(prof.Kernels[0].Name == "" || prof.Kernels[0].Name == "mcprof_kernel") {
				prof.Kernels[0].Name = cfg.KernelName
			}
			return prof
		}
		if prof, perr := ParseMcProfilerPath(outDir); perr == nil {
			return applyTargetName(prof), nil
		} else if trimmed := bytes.TrimSpace(stdout); len(trimmed) > 0 && trimmed[0] == '{' {
			prof, jerr := ParseMcProfilerJSON(trimmed)
			if jerr != nil {
				return RawProfile{}, jerr
			}
			return applyTargetName(prof), nil
		} else {
			return RawProfile{}, perr
		}

	case BackendMcTracer:
		traceWorkDir := cfg.WorkDir
		odArg := "trace"
		if traceWorkDir == "" {
			traceWorkDir = outDir
		} else if rel, rerr := filepath.Rel(traceWorkDir, outDir); rerr == nil && !strings.HasPrefix(rel, "/") {
			odArg = filepath.Join(rel, "trace")
		}
		_ = os.MkdirAll(filepath.Join(traceWorkDir, filepath.Dir(odArg)), 0o755)
		argv := BuildMcTracerCommand(cfg, odArg)
		if stdout, stderr, err := cfg.runIsolated(ctx, traceWorkDir, argv); err != nil {
			return RawProfile{}, formatCmdFailure("mctracer failed", err, stdout, stderr)
		}
		return ParseMcProfilerPath(outDir)

	case BackendRocprofV3:
		if runtime.GOOS == "linux" && (cfg.ProfilerBin == "" || strings.EqualFold(filepath.Base(cfg.ProfilerBin), "rocprofv3")) {
			if _, kfdErr := os.Stat("/dev/kfd"); os.IsNotExist(kfdErr) {
				if _, dxgErr := os.Stat("/dev/dxg"); dxgErr == nil {
					return RawProfile{}, fmt.Errorf("rocprofv3 skipped on WSL2 (/dev/dxg without /dev/kfd)")
				}
			}
		}
		argv := BuildRocprofV3Command(cfg, outDir)
		if stdout, stderr, err := cfg.runIsolated(ctx, "", argv); err != nil {
			return RawProfile{}, formatCmdFailure("rocprofv3 failed", err, stdout, stderr)
		}
		matches, _ := filepath.Glob(filepath.Join(outDir, "*kernel_stats.csv"))
		if len(matches) == 0 {
			// rocprofv3 writes no kernel_stats.csv when nothing was dispatched, but always writes agent_info.csv,
			// whose Name column lists the CPUs and GPUs of the host.
			return RawProfile{}, fmt.Errorf("rocprofv3 wrote no kernel_stats.csv: no kernel dispatch was captured")
		}
		raw, err := os.ReadFile(matches[0])
		if err != nil {
			return RawProfile{}, err
		}
		return ParseRocprofCSV(raw)

	case BackendCustom:
		if len(cfg.CustomCmd) == 0 {
			return RawProfile{}, fmt.Errorf("custom backend requires CustomCmd template")
		}
		outFile := filepath.Join(outDir, "profile.json")
		argv := make([]string, len(cfg.CustomCmd))
		for i, p := range cfg.CustomCmd {
			s := strings.ReplaceAll(p, "{out_dir}", outDir)
			s = strings.ReplaceAll(s, "{out_file}", outFile)
			argv[i] = s
		}
		stdout, stderr, err := cfg.runIsolated(ctx, "", argv)
		if err != nil {
			return RawProfile{}, fmt.Errorf("custom profiler failed: %w (stderr=%s)", err, string(stderr))
		}
		if _, serr := os.Stat(outFile); serr == nil {
			return parseOffline(BackendCustom, outFile)
		}
		return parseCustomProfileJSON(stdout, "custom profiler output invalid JSON")

	default:
		return RawProfile{}, fmt.Errorf("unsupported profiler backend %q", cfg.Backend)
	}
}

// Run executes offline parsing or live profiling, runs Rust physical diagnosis,
// and optionally archives the raw report + compact summary as an L2 profile episode.
func Run(cfg RunConfig) (verify.ProfileAnalysisReport, error) {
	rep, _, err := runWithRaw(cfg)
	return rep, err
}

func runWithRaw(cfg RunConfig) (verify.ProfileAnalysisReport, RawProfile, error) {
	backend := strings.ToLower(strings.TrimSpace(cfg.Backend))
	if backend == "" {
		return verify.ProfileAnalysisReport{}, RawProfile{}, fmt.Errorf("backend is required (ncu, nsys, mcprofiler, mctracer, rocprofv3, custom)")
	}
	cfg.Backend = backend
	if cfg.Verifier == nil {
		return verify.ProfileAnalysisReport{}, RawProfile{}, fmt.Errorf("verifier client is required")
	}

	arch := cfg.ArchSpec
	if arch == nil && cfg.ArchSpecPath != "" {
		loaded, err := LoadArchSpec(cfg.ArchSpecPath)
		if err != nil {
			return verify.ProfileAnalysisReport{}, RawProfile{}, err
		}
		arch = loaded
	}

	var (
		rawProf RawProfile
		err     error
	)
	if cfg.ParseFile != "" {
		rawProf, err = parseOffline(backend, cfg.ParseFile)
	} else {
		rawProf, err = captureLive(cfg)
	}
	if err != nil {
		return verify.ProfileAnalysisReport{}, RawProfile{}, err
	}
	stripHarnessScaffoldKernels(&rawProf)

	archName := ""
	if arch != nil {
		archName = arch.Name
	}
	EnrichProfileKernelSources(&rawProf, collectDefaultSearchRoots(cfg), archName)

	rep, err := cfg.Verifier.AnalyzeProfile(verify.ProfileAnalyzeRequest{
		Backend:                    rawProf.Backend,
		Kernels:                    rawProf.Kernels,
		ArchSpec:                   arch,
		CollectorMissingDimensions: rawProf.MissingDimensions,
		CollectorWarnings:          rawProf.Warnings,
	})
	if err != nil {
		return verify.ProfileAnalysisReport{}, rawProf, err
	}

	if strings.TrimSpace(cfg.StageTracePath) != "" {
		stRep, stErr := LoadAndAlignStageTrace(cfg.Verifier, cfg.StageTracePath)
		if stErr != nil {
			return verify.ProfileAnalysisReport{}, rawProf, stErr
		}
		rep.StageTrace = stRep
		if len(rep.Kernels) > 0 && len(stRep.TopBlockers) > 0 {
			rep.Kernels[0].RecommendedLevers = dedupStrings(append(
				rep.Kernels[0].RecommendedLevers,
				formatStageTraceLever(stRep.TopBlockers[0]),
			))
		}
	}

	if cfg.MemoryStore != nil {
		id := cfg.EpisodeID
		if id == "" {
			id = fmt.Sprintf("prof-%s-%d", backend, time.Now().UTC().UnixNano())
		}
		primary := "none"
		if len(rep.Kernels) > 0 {
			primary = fmt.Sprintf("%s:%s", rep.Kernels[0].Name, rep.Kernels[0].Bottleneck)
		}
		summary := fmt.Sprintf("profile backend=%s coverage=%s kernels=%d primary=%s warnings=%d",
			rep.Backend, rep.Coverage.Overall, rep.Coverage.KernelsAnalyzed, primary, len(rep.Warnings))
		compactJSON, _ := json.MarshalIndent(rep, "", "  ")
		ep, merr := cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
			ID:         id,
			Kind:       "profile",
			Cases:      cfg.Cases,
			Family:     cfg.Family,
			Verdict:    strings.ToUpper(rep.Coverage.Overall),
			Summary:    summary,
			Content:    string(compactJSON),
			ProfileRaw: rawProf.RawBytes,
		})
		if merr != nil {
			rep.Warnings = append(rep.Warnings, fmt.Sprintf("profile episode %q was not archived: %v", id, merr))
		} else {
			rep.EpisodeID = ep.ID
		}
	}
	return rep, rawProf, nil
}

// NewProfilerProbe wraps a profiler RunConfig as a canonical L0 probe.Probe.
func NewProfilerProbe(id string, cfg RunConfig) probe.Probe {
	if id == "" {
		id = "profiler-" + strings.ToLower(strings.TrimSpace(cfg.Backend))
	}
	return probe.NewFuncProbe(id, probe.KindProfiler, func(_ context.Context) probe.Report {
		rep, rawProf, err := runWithRaw(cfg)
		if err != nil {
			return probe.Report{
				ProbeID:  id,
				Kind:     probe.KindProfiler,
				Status:   probe.StatusFail,
				Coverage: probe.CoveragePartial,
				Reasons:  []string{err.Error()},
			}
		}
		metrics := map[string]any{
			"backend":          rep.Backend,
			"kernels_analyzed": rep.Coverage.KernelsAnalyzed,
			"overall_coverage": rep.Coverage.Overall,
			"has_hardware_pmu": hasHardwarePMUCounters(rawProf.Kernels),
			"summary":          summarizeReportWithRaw(rep, rawProf.Kernels),
		}
		if ranked := rankKernels(rep, rawProf.Kernels); len(ranked) > 0 {
			primary := ranked[0]
			for _, cand := range ranked {
				if cand.diag.Patchable == nil || *cand.diag.Patchable {
					primary = cand
					break
				}
			}
			metrics["primary_kernel"] = primary.diag.Name
			metrics["primary_bottleneck"] = primary.diag.Bottleneck
			metrics["kernel_count"] = len(ranked)
			topUs := deviceUs(primary.diag)
			metrics["max_device_time_us"] = topUs
			if primary.sharePct > 0 {
				metrics["top_kernel_share_pct"] = primary.sharePct
			}
		}
		for _, rk := range rawProf.Kernels {
			for _, key := range []string{"host_launch_gap_us", "gpu_idle_ratio", "implicit_glue_pct", "comm_overlap_ratio"} {
				if v, ok := rk.RawMetrics[key]; ok {
					metrics[key] = v
				}
			}
		}
		status := probe.StatusPass
		if len(rep.Warnings) > 0 {
			status = probe.StatusWarn
		}
		cov := probe.CoverageComplete
		if rep.Coverage.Overall != "complete" {
			cov = probe.CoveragePartial
		}
		return probe.Report{
			ProbeID:     id,
			Kind:        probe.KindProfiler,
			Status:      status,
			Coverage:    cov,
			Metrics:     metrics,
			Reasons:     rep.Warnings,
			ArtifactRef: rep.EpisodeID,
		}
	})
}

type rankedKernel struct {
	diag     verify.KernelDiagnosis
	totalUs  float64
	sharePct float64
}

func rankKernels(rep verify.ProfileAnalysisReport, rawKernels []verify.ProfileKernelInput) []rankedKernel {
	if len(rep.Kernels) == 0 {
		return nil
	}
	byName := make(map[string]verify.ProfileKernelInput, len(rawKernels))
	for _, rk := range rawKernels {
		if _, exists := byName[rk.Name]; !exists {
			byName[rk.Name] = rk
		}
	}
	ranked := make([]rankedKernel, len(rep.Kernels))
	var sumTotalUs float64
	anyPct := false
	for i, k := range rep.Kernels {
		rk := rankedKernel{diag: k, totalUs: deviceUs(k)}
		var raw *verify.ProfileKernelInput
		if i < len(rawKernels) && rawKernels[i].Name == k.Name {
			raw = &rawKernels[i]
		} else if found, ok := byName[k.Name]; ok {
			raw = &found
		}
		if raw != nil {
			if raw.RawMetrics != nil {
				if tot, ok := raw.RawMetrics["total_time_us"]; ok && tot > 0 {
					rk.totalUs = tot
				} else if rk.totalUs > 0 && raw.Calls != nil && *raw.Calls > 0 {
					rk.totalUs *= float64(*raw.Calls)
				}
				if pct, ok := raw.RawMetrics["time_pct"]; ok && pct > 0 {
					rk.sharePct = pct
					anyPct = true
				}
			} else if rk.totalUs > 0 && raw.Calls != nil && *raw.Calls > 0 {
				rk.totalUs *= float64(*raw.Calls)
			}
		}
		if rk.totalUs > 0 {
			sumTotalUs += rk.totalUs
		}
		ranked[i] = rk
	}
	if !anyPct && sumTotalUs > 0 {
		for i := range ranked {
			if ranked[i].totalUs > 0 {
				ranked[i].sharePct = 100.0 * ranked[i].totalUs / sumTotalUs
			}
		}
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		if anyPct && ranked[i].sharePct != ranked[j].sharePct {
			return ranked[i].sharePct > ranked[j].sharePct
		}
		if ranked[i].totalUs != ranked[j].totalUs {
			return ranked[i].totalUs > ranked[j].totalUs
		}
		return deviceUs(ranked[i].diag) > deviceUs(ranked[j].diag)
	})
	return ranked
}

// summarizeReportWithRaw renders the diagnosis of the slowest kernels in a few lines, including per-subkernel
// GPU time share (%) when multiple sub-kernels are present.
func summarizeReportWithRaw(rep verify.ProfileAnalysisReport, rawKernels []verify.ProfileKernelInput) string {
	ranked := rankKernels(rep, rawKernels)
	var lines []string
	for i, rk := range ranked {
		if i >= 3 {
			break
		}
		k := rk.diag
		line := fmt.Sprintf("%s: bottleneck=%s", k.Name, k.Bottleneck)
		if k.SourceFile != "" {
			if k.SourceLine != nil && *k.SourceLine > 0 {
				line += fmt.Sprintf(" [src=%s:%d]", k.SourceFile, *k.SourceLine)
			} else {
				line += fmt.Sprintf(" [src=%s]", k.SourceFile)
			}
		}
		if k.Patchable != nil && !*k.Patchable {
			kind := k.NonPatchableKind
			if kind == "" {
				kind = "unknown"
			}
			line += fmt.Sprintf(" [non_patchable=%s]", kind)
		}
		if us := deviceUs(k); us > 0 {
			if len(ranked) > 1 && rk.sharePct > 0 {
				line += fmt.Sprintf(", hotspot=%.1f%% (%.1fus)", rk.sharePct, us)
			} else {
				line += fmt.Sprintf(", %.1fus", us)
			}
		}
		if k.Occupancy.OccupancyPct != nil {
			line += fmt.Sprintf(", occupancy=%.0f%% (limit: %s)", *k.Occupancy.OccupancyPct, k.Occupancy.LimitingFactor)
		}
		if raw := findRawKernelForDiag(k.Name, i, rawKernels); raw != nil {
			if raw.ComputePct != nil {
				line += fmt.Sprintf(", compute=%.1f%%", *raw.ComputePct)
			}
			if raw.MemoryPct != nil {
				line += fmt.Sprintf(", memory=%.1f%%", *raw.MemoryPct)
			}
			if raw.L2HitPct != nil {
				line += fmt.Sprintf(", l2_hit=%.1f%%", *raw.L2HitPct)
			}
			if len(raw.StallTop) > 0 && raw.StallTop[0].Reason != "" {
				line += fmt.Sprintf(", top_stall=%s(%.1f%%)", raw.StallTop[0].Reason, raw.StallTop[0].Pct)
			}
		}
		if len(k.RecommendedLevers) > 0 {
			line += "; levers: " + strings.Join(k.RecommendedLevers, ", ")
		}
		if len(k.AntiPatterns) > 0 {
			line += "; anti-patterns: " + strings.Join(k.AntiPatterns, ", ")
		}
		lines = append(lines, line)
	}
	if len(lines) > 0 && len(rep.Coverage.MissingDimensions) > 0 {
		lines = append(lines, "not measured: "+strings.Join(rep.Coverage.MissingDimensions, ", "))
	}
	return strings.Join(lines, "\n")
}

func deviceUs(k verify.KernelDiagnosis) float64 {
	if k.DeviceTimeUs == nil {
		return 0
	}
	return *k.DeviceTimeUs
}

func findRawKernelForDiag(name string, idx int, rawKernels []verify.ProfileKernelInput) *verify.ProfileKernelInput {
	if idx >= 0 && idx < len(rawKernels) && rawKernels[idx].Name == name {
		return &rawKernels[idx]
	}
	for i := range rawKernels {
		if rawKernels[i].Name == name {
			return &rawKernels[i]
		}
	}
	return nil
}

func hasHardwarePMUCounters(kernels []verify.ProfileKernelInput) bool {
	for _, k := range kernels {
		if k.ComputePct != nil || k.MemoryPct != nil || k.L2HitPct != nil || k.WaveLifeCycles != nil || len(k.StallTop) > 0 {
			return true
		}
	}
	return false
}

func stripHarnessScaffoldKernels(prof *RawProfile) {
	if prof == nil || len(prof.Kernels) <= 1 {
		return
	}
	kept := make([]verify.ProfileKernelInput, 0, len(prof.Kernels))
	var keptHints []kernelTraceHint
	hasHints := len(prof.traceHints) == len(prof.Kernels)
	for i, k := range prof.Kernels {
		if isHarnessScaffoldKernelName(k.Name) {
			continue
		}
		kept = append(kept, k)
		if hasHints {
			keptHints = append(keptHints, prof.traceHints[i])
		}
	}
	if len(kept) > 0 && len(kept) < len(prof.Kernels) {
		prof.Kernels = kept
		if hasHints {
			prof.traceHints = keptHints
		}
	}
}

// resolveMcProfilerInstallDir resolves symlinks (such as /opt/maca/bin/mcProfiler ->
// /opt/linux-perf-kit/mcProfiler-ubuntu18/mcProfiler) so CWD points to the real directory
// containing relative `config/*.pcd` and `profiler_server`.
func resolveMcProfilerInstallDir(bin string) (resolvedBin, installDir string) {
	cand := strings.TrimSpace(bin)
	if cand == "" {
		cand = "mcProfiler"
	}
	if !filepath.IsAbs(cand) && !strings.ContainsRune(cand, filepath.Separator) {
		if lp, err := proc.LookPath(cand); err == nil && lp != "" {
			cand = lp
		}
	}
	if realPath, err := filepath.EvalSymlinks(cand); err == nil && realPath != "" {
		cand = realPath
	}
	if absPath, err := filepath.Abs(cand); err == nil && absPath != "" {
		if info, serr := os.Stat(absPath); serr == nil && !info.IsDir() {
			dir := filepath.Dir(absPath)
			return absPath, dir
		}
	}
	if bin != "" {
		dir := filepath.Dir(bin)
		if dir != "." && dir != "" {
			if info, serr := os.Stat(dir); serr == nil && info.IsDir() {
				return bin, dir
			}
		}
	}
	return bin, ""
}

// maybeStartEphemeralMcProfilerServer launches `./profiler_server --host 127.0.0.1 --port <ephemeral>`
// inside its own isolated process group when present alongside `mcProfiler`. Official mcProfiler 3.10.x
// has a non-daemon Flask thread race when self-spawning its server and defaults to 0.0.0.0:50123;
// pre-starting an ephemeral loopback server guarantees synchronous CLI exit and zero residual processes.
func maybeStartEphemeralMcProfilerServer(parentCtx context.Context, workDir string, env []string) (int, func()) {
	noop := func() {}
	if workDir == "" {
		return 0, noop
	}
	srvBin := filepath.Join(workDir, "profiler_server")
	info, err := os.Stat(srvBin)
	if err != nil || info.IsDir() || (runtime.GOOS != "windows" && info.Mode()&0o111 == 0) {
		return 0, noop
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, noop
	}
	tcpAddr, ok := ln.Addr().(*net.TCPAddr)
	_ = ln.Close()
	if !ok || tcpAddr.Port <= 0 {
		return 0, noop
	}
	port := tcpAddr.Port

	srvCtx, cancel := context.WithCancel(parentCtx)
	errCh := make(chan error, 1)
	go func() {
		// best-effort: ephemeral loopback daemon exits via srvCtx cancellation; TCP dial below gates readiness
		_, runErr := proc.RunIsolated(srvCtx, proc.RunOptions{
			Command:      []string{srvBin, "--host", "127.0.0.1", "--port", strconv.Itoa(port)},
			Dir:          workDir,
			Env:          env,
			GuardOrphans: true,
		})
		errCh <- runErr
	}()

	stop := func() {
		cancel()
		select {
		case <-errCh:
		case <-time.After(3 * time.Second):
		}
	}

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) {
		if parentCtx.Err() != nil {
			stop()
			return 0, noop
		}
		select {
		case serr := <-errCh:
			if serr != nil {
				cancel()
				return 0, noop
			}
			cancel()
			return 0, noop
		default:
		}
		conn, derr := net.DialTimeout("tcp", addr, 200*time.Millisecond)
		if derr == nil {
			_ = conn.Close()
			return port, stop
		}
		time.Sleep(150 * time.Millisecond)
	}
	stop()
	return 0, noop
}
