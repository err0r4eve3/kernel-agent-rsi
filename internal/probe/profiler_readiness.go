package probe

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
)

// ProfilerReadiness summarizes available profiling capabilities across the three tiers:
//  1. "hardware_pmu"    — vendor hardware counter profiler (ncu, mcProfiler, mxprof, rocprofv3)
//  2. "timeline_tracer" — kernel/host launch timeline tracer (nsys, mcTracer, rocprof)
//  3. "compiler_static" — offline compiler register/spill/shared-mem & cycle-timer fallback
//  4. "none"            — no profiler or compiler diagnostic binary detected
type ProfilerReadiness struct {
	Tier               string   `json:"tier"`
	HardwarePMU        []string `json:"hardware_pmu,omitempty"`
	TimelineTracers    []string `json:"timeline_tracers,omitempty"`
	StaticCompilers    []string `json:"static_compilers,omitempty"`
	UnlinkedVendorBins []string `json:"unlinked_vendor_bins,omitempty"`
	Summary            string   `json:"summary"`
}

// ProfilerCandidate pairs a discovered vendor profiler binary with its canonical tier and backend name.
type ProfilerCandidate struct {
	Tier     string `json:"tier"`     // "hardware_pmu" | "timeline_tracer"
	Backend  string `json:"backend"`  // "ncu" | "nsys" | "mcprofiler" | "mctracer" | "rocprofv3"
	Platform string `json:"platform"` // "cuda" | "maca" | "rocm"
	Binary   string `json:"binary"`   // resolved executable path (including unlinked vendor SDK roots)
}

// OrderedCandidates returns discovered vendor profiler candidates ordered from Tier 1 (hardware_pmu)
// to Tier 2 (timeline_tracer) and filtered/prioritized by platformHint (e.g. "sm_80", "xcore1500",
// "gfx1100", "nvidia-smi", "mx-smi", "rocm-smi"). When platformHint does not identify a vendor,
// all discovered supported candidates are returned in tier order.
func (pr ProfilerReadiness) OrderedCandidates(platformHint string) []ProfilerCandidate {
	target := normalizeProfilerPlatform(platformHint)
	var all []ProfilerCandidate
	add := func(tier, binPath string) {
		backend, plat, ok := classifyProfilerBinary(filepath.Base(binPath), tier)
		if !ok {
			return
		}
		for _, existing := range all {
			if existing.Backend == backend && existing.Binary == binPath {
				return
			}
		}
		all = append(all, ProfilerCandidate{
			Tier:     tier,
			Backend:  backend,
			Platform: plat,
			Binary:   binPath,
		})
	}
	for _, p := range pr.HardwarePMU {
		add("hardware_pmu", p)
	}
	for _, p := range pr.TimelineTracers {
		add("timeline_tracer", p)
	}
	// On ROCm, rocprofv3 --stats --kernel-trace also acts as the Tier 2 timeline tracer in WSL2 /
	// unprivileged containers where /dev/kfd hardware counters are unavailable.
	for _, p := range pr.HardwarePMU {
		if strings.EqualFold(filepath.Base(p), "rocprofv3") {
			add("timeline_tracer", p)
		}
	}
	if target == "" {
		return all
	}
	var matched []ProfilerCandidate
	for _, c := range all {
		if c.Platform == target {
			matched = append(matched, c)
		}
	}
	return matched
}

func normalizeProfilerPlatform(hint string) string {
	h := strings.ToLower(strings.TrimSpace(hint))
	switch {
	case h == "":
		return ""
	case strings.Contains(h, "maca") || strings.Contains(h, "metax") || strings.Contains(h, "xcore") ||
		strings.Contains(h, "c600") || strings.Contains(h, "c500") || strings.Contains(h, "mx-smi"):
		return "maca"
	case strings.Contains(h, "rocm") || strings.Contains(h, "gfx") || strings.Contains(h, "hip") ||
		strings.Contains(h, "amd") || strings.Contains(h, "rdna") || strings.Contains(h, "cdna"):
		return "rocm"
	case strings.Contains(h, "cuda") || strings.Contains(h, "nvidia") || strings.Contains(h, "sm_") ||
		strings.Contains(h, "sm8") || strings.Contains(h, "sm9") || strings.Contains(h, "sm10") ||
		strings.Contains(h, "ptx"):
		return "cuda"
	default:
		return ""
	}
}

func classifyProfilerBinary(base, tier string) (backend, platform string, ok bool) {
	b := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(base)), ".exe")
	switch b {
	case "ncu":
		return "ncu", "cuda", true
	case "nsys":
		return "nsys", "cuda", true
	case "mcprofiler", "mxprof":
		return "mcprofiler", "maca", true
	case "mctracer":
		return "mctracer", "maca", true
	case "rocprofv3":
		if tier == "timeline_tracer" {
			return "rocprofv3", "rocm", true
		}
		return "rocprofv3", "rocm", true
	default:
		return "", "", false
	}
}

// DetectProfilerReadiness inspects PATH (or pathEnv when non-empty) and standard vendor SDK
// roots (CUDA, MACA, ROCm, plus extraVendorDirs) without spawning any subprocesses.
func DetectProfilerReadiness(pathEnv string, extraVendorDirs []string) ProfilerReadiness {
	if pathEnv == "" {
		pathEnv = os.Getenv("PATH")
	}
	pathDirs := filepath.SplitList(pathEnv)
	onPathSet := make(map[string]bool, len(pathDirs))
	for _, d := range pathDirs {
		if d = strings.TrimSpace(d); d != "" {
			onPathSet[filepath.Clean(d)] = true
		}
	}

	vendorDirs := defaultVendorProfilerDirs()
	for _, d := range extraVendorDirs {
		if d = strings.TrimSpace(d); d != "" {
			vendorDirs = append(vendorDirs, filepath.Clean(d))
		}
	}

	findTool := func(names []string, checkVendor bool) (found []string, unlinked []string) {
		seenName := make(map[string]bool, len(names))
		for _, name := range names {
			for _, dir := range pathDirs {
				if dir == "" {
					continue
				}
				if p, ok := isExecutableFile(filepath.Join(dir, name)); ok {
					found = append(found, p)
					seenName[name] = true
					break
				}
			}
			if seenName[name] || !checkVendor {
				continue
			}
			for _, dir := range vendorDirs {
				if p, ok := isExecutableFile(filepath.Join(dir, name)); ok {
					found = append(found, p)
					if !onPathSet[filepath.Clean(dir)] {
						unlinked = append(unlinked, p)
					}
					seenName[name] = true
					break
				}
			}
		}
		return found, unlinked
	}

	pmu, unlinkedPMU := findTool([]string{"ncu", "mcProfiler", "mxprof", "rocprofv3"}, true)
	tracers, unlinkedTracers := findTool([]string{"nsys", "mcTracer", "rocprof"}, true)
	compilers, _ := findTool([]string{"nvcc", "ptxas", "mxcc", "hipcc", "python3", "cc"}, false)

	var unlinked []string
	for _, p := range append(unlinkedPMU, unlinkedTracers...) {
		if !slices.Contains(unlinked, p) {
			unlinked = append(unlinked, p)
		}
	}

	tier := "none"
	switch {
	case len(pmu) > 0:
		tier = "hardware_pmu"
	case len(tracers) > 0:
		tier = "timeline_tracer"
	case len(compilers) > 0:
		tier = "compiler_static"
	}

	var parts []string
	parts = append(parts, "tier="+tier)
	if len(pmu) > 0 {
		parts = append(parts, "pmu="+joinBaseNames(pmu))
	}
	if len(tracers) > 0 {
		parts = append(parts, "tracer="+joinBaseNames(tracers))
	}
	if len(compilers) > 0 {
		parts = append(parts, "static="+joinBaseNames(compilers))
	}
	if tier != "hardware_pmu" {
		parts = append(parts, "fallback=static-register-spill-occupancy(ptxas/dlink-asm/triton)+offline-cycle-probe")
	}
	if len(unlinked) > 0 {
		parts = append(parts, fmt.Sprintf("not_on_PATH=%s (run install.sh to symlink into ~/.local/bin)", strings.Join(unlinked, ",")))
	}

	return ProfilerReadiness{
		Tier:               tier,
		HardwarePMU:        pmu,
		TimelineTracers:    tracers,
		StaticCompilers:    compilers,
		UnlinkedVendorBins: unlinked,
		Summary:            strings.Join(parts, "; "),
	}
}

func defaultVendorProfilerDirs() []string {
	var raw []string
	for _, envKey := range []string{"MACA_PATH", "MACA_HOME"} {
		if v := strings.TrimSpace(os.Getenv(envKey)); v != "" {
			raw = append(raw,
				filepath.Join(v, "tools", "mcProfiler"),
				filepath.Join(v, "tools", "mcProfiler", "bin"),
				filepath.Join(v, "tools", "mcTracer"),
				filepath.Join(v, "tools", "mcTracer", "bin"),
				filepath.Join(v, "bin"),
			)
		}
	}
	raw = append(raw,
		"/opt/maca/tools/mcProfiler",
		"/opt/maca/tools/mcProfiler/bin",
		"/opt/maca/tools/mcTracer",
		"/opt/maca/tools/mcTracer/bin",
		"/opt/maca/bin",
	)
	if v := strings.TrimSpace(os.Getenv("CUDA_HOME")); v != "" {
		raw = append(raw, filepath.Join(v, "bin"))
	}
	raw = append(raw, "/usr/local/cuda/bin")
	if v := strings.TrimSpace(os.Getenv("ROCM_PATH")); v != "" {
		raw = append(raw, filepath.Join(v, "bin"))
	}
	raw = append(raw, "/opt/rocm/bin")

	seen := make(map[string]bool, len(raw))
	out := make([]string, 0, len(raw))
	for _, d := range raw {
		c := filepath.Clean(d)
		if !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	return out
}

func isExecutableFile(p string) (string, bool) {
	candidates := []string{p}
	if runtime.GOOS == "windows" && filepath.Ext(p) == "" {
		candidates = append(candidates, p+".exe")
	}
	for _, cand := range candidates {
		info, err := os.Stat(cand)
		if err != nil || info.IsDir() {
			continue
		}
		if runtime.GOOS == "windows" || info.Mode()&0o111 != 0 {
			return cand, true
		}
	}
	return "", false
}

func joinBaseNames(paths []string) string {
	names := make([]string, 0, len(paths))
	for _, p := range paths {
		names = append(names, filepath.Base(p))
	}
	return strings.Join(names, ",")
}
