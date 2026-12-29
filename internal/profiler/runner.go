package profiler

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// DefaultLiveProfileTimeout bounds live vendor profiler captures so hung RPC/PMU subprocesses
// (e.g., mcTracer inside isolated containers) cannot stall a campaign.
const DefaultLiveProfileTimeout = 45 * time.Second

func formatCmdFailure(prefix string, err error, stdout, stderr []byte) error {
	errStr := strings.TrimSpace(string(stderr))
	outStr := strings.TrimSpace(string(stdout))
	if len(errStr) > 600 {
		errStr = errStr[:600] + "..."
	}
	if len(outStr) > 600 {
		outStr = outStr[:600] + "..."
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
		var prof RawProfile
		if err := json.Unmarshal(raw, &prof); err != nil {
			return RawProfile{}, fmt.Errorf("parse custom profile JSON: %w", err)
		}
		if prof.Backend == "" {
			prof.Backend = BackendCustom
		}
		prof.RawBytes = raw
		return prof, nil
	default:
		return RawProfile{}, fmt.Errorf("unsupported profiler backend %q (expected ncu, nsys, mcprofiler, mctracer, rocprofv3, custom)", backend)
	}
}

func captureLive(cfg RunConfig) (RawProfile, error) {
	if cfg.HostGuard != nil && (cfg.HostGuard.MinFreeMemMB > 0 || cfg.HostGuard.MaxRunnableProcs > 0) {
		if grep := probe.CheckHost(probe.HostConfig{
			MinFreeMemMB:     cfg.HostGuard.MinFreeMemMB,
			MaxRunnableProcs: cfg.HostGuard.MaxRunnableProcs,
		}); !grep.Passed() {
			return RawProfile{}, fmt.Errorf("host guard blocked profiler run: %s", strings.Join(grep.Reasons, "; "))
		}
	}
	timeout := time.Duration(cfg.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = DefaultLiveProfileTimeout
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
			rc := cfg
			rc.CaptureRange = useRange
			if useRange {
				rc.Env = withEnvKV(cfg.Env, "KARSI_CUDA_PROFILER_RANGE", "1")
			} else {
				rc.Env = withEnvKV(cfg.Env, "KARSI_CUDA_PROFILER_RANGE", "0")
			}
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
			rc := cfg
			rc.CaptureRange = useRange
			if useRange {
				rc.Env = withEnvKV(cfg.Env, "KARSI_CUDA_PROFILER_RANGE", "1")
			} else {
				rc.Env = withEnvKV(cfg.Env, "KARSI_CUDA_PROFILER_RANGE", "0")
			}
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
		argv := BuildMcProfilerCommand(cfg, outDir)
		workDir := cfg.WorkDir
		if workDir == "" && cfg.ProfilerBin != "" {
			dir := filepath.Dir(cfg.ProfilerBin)
			if dir != "." && dir != "" {
				if info, serr := os.Stat(dir); serr == nil && info.IsDir() {
					workDir = dir
				}
			}
		}
		stdout, stderr, err := cfg.runIsolated(ctx, workDir, argv)
		if err != nil {
			return RawProfile{}, formatCmdFailure("mcprofiler failed", err, stdout, stderr)
		}
		if prof, perr := ParseMcProfilerPath(outDir); perr == nil {
			return prof, nil
		} else if trimmed := bytes.TrimSpace(stdout); len(trimmed) > 0 && trimmed[0] == '{' {
			return ParseMcProfilerJSON(trimmed)
		} else {
			return RawProfile{}, perr
		}

	case BackendMcTracer:
		argv := BuildMcTracerCommand(cfg, outDir)
		if stdout, stderr, err := cfg.runIsolated(ctx, cfg.WorkDir, argv); err != nil {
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
			matches, _ = filepath.Glob(filepath.Join(outDir, "*.csv"))
		}
		if len(matches) == 0 {
			return RawProfile{}, fmt.Errorf("rocprofv3 produced no CSV stats in %q", outDir)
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
		var prof RawProfile
		if err := json.Unmarshal(bytes.TrimSpace(stdout), &prof); err != nil {
			return RawProfile{}, fmt.Errorf("custom profiler output invalid JSON: %w", err)
		}
		if prof.Backend == "" {
			prof.Backend = BackendCustom
		}
		prof.RawBytes = stdout
		return prof, nil

	default:
		return RawProfile{}, fmt.Errorf("unsupported profiler backend %q", cfg.Backend)
	}
}

// Run executes offline parsing or live profiling, runs Rust physical diagnosis,
// and optionally archives the raw report + compact summary as an L2 profile episode.
func Run(cfg RunConfig) (verify.ProfileAnalysisReport, error) {
	backend := strings.ToLower(strings.TrimSpace(cfg.Backend))
	if backend == "" {
		return verify.ProfileAnalysisReport{}, fmt.Errorf("backend is required (ncu, nsys, mcprofiler, mctracer, rocprofv3, custom)")
	}
	cfg.Backend = backend
	if cfg.Verifier == nil {
		return verify.ProfileAnalysisReport{}, fmt.Errorf("verifier client is required")
	}

	arch := cfg.ArchSpec
	if arch == nil && cfg.ArchSpecPath != "" {
		loaded, err := LoadArchSpec(cfg.ArchSpecPath)
		if err != nil {
			return verify.ProfileAnalysisReport{}, err
		}
		arch = loaded
	}

	var (
		rawProf RawProfile
		err     error
	)
	rep, rawProf, err := runWithRaw(cfg)
	if err != nil {
		return verify.ProfileAnalysisReport{}, err
	}
	_ = rawProf
	return rep, nil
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
		if merr == nil {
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
			"summary":          summarizeReportWithRaw(rep, rawProf.Kernels),
		}
		if ranked := rankKernels(rep, rawProf.Kernels); len(ranked) > 0 {
			primary := ranked[0]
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
			if rk.RawMetrics == nil {
				continue
			}
			if v, ok := rk.RawMetrics["host_launch_gap_us"]; ok {
				metrics["host_launch_gap_us"] = v
			}
			if v, ok := rk.RawMetrics["gpu_idle_ratio"]; ok {
				metrics["gpu_idle_ratio"] = v
			}
			if v, ok := rk.RawMetrics["implicit_glue_pct"]; ok {
				metrics["implicit_glue_pct"] = v
			}
			if v, ok := rk.RawMetrics["comm_overlap_ratio"]; ok {
				metrics["comm_overlap_ratio"] = v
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
