package profiler

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var brokenVendorBackends sync.Map

func isDeterministicProfilerHardFailure(errMsg string) bool {
	low := strings.ToLower(errMsg)
	for _, tok := range []string{
		"err_nvgpuctrperm",
		"permission denied",
		"unrecognised option",
		"unknown option",
		"executable file not found",
		"exit status 127",
		"no such file",
		"error 26",
		"error 38",
		"sigabrt",
		"counter group",
		"invalid counter",
		"hw counter",
		"rpc connect",
		"connection refused",
		"context deadline exceeded",
	} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

// CascadeConfig drives the 3-tier profiler waterfall:
//
//	Tier 1: Hardware PMU (ncu, mcProfiler/mxprof, rocprofv3 with counters)
//	Tier 2: Timeline Tracer (nsys, mcTracer, rocprofv3 --stats --kernel-trace)
//	Tier 3: Adapter runtime/sub-kernel hotspot trace + Lowered-IR static analysis (dlink-asm, amdgcn, ptx, ttgir)
type CascadeConfig struct {
	Base             RunConfig
	ExplicitBackend  string // "" or "auto" runs the full cascade; specific backend tries that backend first
	PlatformHint     string // arch / monitor hint (e.g. "sm_80", "xcore1500", "gfx1100")
	CacheDir         string // candidate cache dir inspected for lowered IR artifacts
	Readiness        *probe.ProfilerReadiness
	ProbeRegistry    *probe.Registry
	SearchRoots      []string // optional kernel/workspace roots for TraceLens source resolution
	AdapterProfileFn func() (backend, text, reason string)
}

// CascadeResult captures the richest hotspot profile obtainable on the current host/container.
type CascadeResult struct {
	TierUsed    string   `json:"TierUsed"`
	BackendUsed string   `json:"BackendUsed"`
	Summary     string   `json:"Summary"`
	Reason      string   `json:"Reason"`
	Fallbacks   []string `json:"Fallbacks"`
}

// RunCascade executes the platform-matched profiler cascade and fuses vendor PMU/timeline hotspot shares
// with adapter runtime metrics and Tier-3 lowered-IR static register/wait-distance diagnostics.
func RunCascade(cfg CascadeConfig) CascadeResult {
	eff := strings.ToLower(strings.TrimSpace(cfg.ExplicitBackend))
	readiness := probe.ProfilerReadiness{}
	if cfg.Readiness != nil {
		readiness = *cfg.Readiness
	} else {
		readiness = probe.DetectProfilerReadiness("", nil)
	}

	var fallbacks []string
	var vendorTier, vendorBackend, vendorSummary string
	vendorComplete := false

	if eff == "resident" {
		var adapterBackend, adapterTxt string
		if cfg.AdapterProfileFn != nil {
			b, txt, rsn := cfg.AdapterProfileFn()
			if strings.TrimSpace(txt) != "" {
				adapterBackend = nonEmptyStr(b, "resident")
				adapterTxt = strings.TrimSpace(txt)
			} else if rsn != "" {
				fallbacks = append(fallbacks, rsn)
			}
		}
		var extras []string
		if ir := diagnoseLoweredIRDir(cfg.Base.Verifier, cfg.CacheDir); ir != "" {
			extras = append(extras, ir)
		}
		if cyc := diagnoseCycleTraceDir(cfg.Base.Verifier, cfg.CacheDir); cyc != "" {
			extras = append(extras, cyc)
		}
		if adapterTxt != "" || len(extras) > 0 {
			used := adapterBackend
			if used == "" {
				used = "ir"
			} else if len(extras) > 0 {
				used += "+ir"
			}
			return composeCascadeResult("compiler_static", used, "", adapterTxt, strings.Join(extras, "\n"), nil)
		}
		return CascadeResult{TierUsed: "none", BackendUsed: "none", Reason: strings.Join(fallbacks, "; ")}
	}

	candidates := selectCascadeCandidates(readiness, cfg.PlatformHint, eff)
	if len(cfg.Base.Command) > 0 && cfg.Base.Verifier != nil {
		runProbe := func(cand probe.ProfilerCandidate, kernelFilter string) (probe.Report, string, bool) {
			cbKey := cand.Binary + "|" + cand.Backend
			if prev, broken := brokenVendorBackends.Load(cbKey); broken {
				prevMsg, _ := prev.(string)
				fallbacks = append(fallbacks, fmt.Sprintf("%s(%s): circuit_open (%s)", cand.Backend, cand.Tier, compactStr(prevMsg)))
				return probe.Report{Status: probe.StatusFail}, "", false
			}
			rc := cfg.Base
			rc.searchRoots = cfg.SearchRoots
			rc.Backend = cand.Backend
			if rc.ProfilerBin == "" {
				rc.ProfilerBin = cand.Binary
			}
			if kernelFilter != "" {
				rc.KernelName = kernelFilter
			}
			probeID := "prof-" + cand.Backend
			pp := NewProfilerProbe(probeID, rc)
			var prep probe.Report
			if cfg.ProbeRegistry != nil {
				cfg.ProbeRegistry.Register(pp)
				prep, _ = cfg.ProbeRegistry.RunOne(rc.Ctx, probeID)
			} else {
				prep = pp.Check(rc.Ctx)
			}
			if prep.Status == probe.StatusFail {
				errMsg := strings.Join(prep.Reasons, "; ")
				if isDeterministicProfilerHardFailure(errMsg) {
					brokenVendorBackends.Store(cbKey, errMsg)
				}
				fallbacks = append(fallbacks, fmt.Sprintf("%s(%s): %s", cand.Backend, cand.Tier, compactStr(errMsg)))
				return prep, "", false
			}
			sum, _ := prep.Metrics["summary"].(string)
			sum = strings.TrimSpace(sum)
			if sum == "" {
				fallbacks = append(fallbacks, fmt.Sprintf("%s(%s): 0 kernels captured", cand.Backend, cand.Tier))
				return prep, "", false
			}
			ovCov, _ := prep.Metrics["overall_coverage"].(string)
			return prep, sum, ovCov == "complete"
		}

		// Top-Down Zoom-In: when auto mode has both an L2 hardware PMU candidate and a distinct
		// L3 timeline tracer candidate (e.g. nsys+ncu or mcTracer+mcProfiler), scout with L3 first
		// to early-exit launch_bound kernels or target L2 PMU strictly at the Top-1 hotspot kernel.
		pmuIdx, tracerIdx := findDistinctZoomInPair(candidates)
		skipIdx := -1
		if (eff == "" || eff == "auto") && strings.TrimSpace(cfg.Base.KernelName) == "" && pmuIdx >= 0 && tracerIdx >= 0 {
			tracerCand := candidates[tracerIdx]
			pmuCand := candidates[pmuIdx]
			scoutPrep, scoutSum, _ := runProbe(tracerCand, "")
			if scoutSum != "" {
				primaryK, _ := scoutPrep.Metrics["primary_kernel"].(string)
				kCount := metricInt(scoutPrep.Metrics, "kernel_count")
				topShare := metricFloat(scoutPrep.Metrics, "top_kernel_share_pct")
				maxUs := metricFloat(scoutPrep.Metrics, "max_device_time_us")
				hostGap := metricFloat(scoutPrep.Metrics, "host_launch_gap_us")
				idleRatio := metricFloat(scoutPrep.Metrics, "gpu_idle_ratio")

				if maxUs > 0 && maxUs < 10.0 && hostGap > 3.0 && idleRatio > 0.35 {
					vendorTier = "timeline_tracer"
					vendorBackend = tracerCand.Backend
					vendorSummary = scoutSum + "\nzoom_in: skipped multi-pass PMU (launch_bound early exit)"
				} else {
					filter := ""
					if (kCount >= 2 && topShare >= 40.0) || (kCount == 1 && pmuCand.Backend == BackendMcProfiler) {
						filter = sanitizeKernelFilter(primaryK)
					}
					pmuPrep, pmuSum, pmuComplete := runProbe(pmuCand, filter)
					if pmuSum == "" && filter != "" && pmuCand.Backend == BackendMcProfiler {
						// Fallback without kernel filter if mangled PMU symbol did not match demangled stem.
						pmuPrep, pmuSum, pmuComplete = runProbe(pmuCand, "")
					}
					if pmuSum != "" {
						hasPMU, _ := pmuPrep.Metrics["has_hardware_pmu"].(bool)
						vendorComplete = pmuComplete
						vendorTier = pmuCand.Tier
						if !vendorComplete && !hasPMU && vendorTier == "hardware_pmu" {
							vendorTier = "timeline_tracer"
						}
						vendorBackend = pmuCand.Backend + "+" + tracerCand.Backend
						if pmuCand.Backend == BackendMcProfiler || (metricInt(pmuPrep.Metrics, "kernel_count") < kCount && kCount >= 2) {
							vendorSummary = scoutSum + "\n" + pmuSum
						} else {
							vendorSummary = pmuSum
						}
					} else {
						// L2 PMU denied/failed: reuse the already-captured L3 scout result without re-running it.
						vendorTier = "timeline_tracer"
						vendorBackend = tracerCand.Backend
						vendorSummary = scoutSum
					}
				}
			} else {
				skipIdx = tracerIdx
			}
		}
		if vendorSummary == "" {
			for i, cand := range candidates {
				if i == skipIdx {
					continue
				}
				pmuPrep, sum, complete := runProbe(cand, "")
				if sum == "" {
					continue
				}
				hasPMU, _ := pmuPrep.Metrics["has_hardware_pmu"].(bool)
				vendorComplete = complete
				vendorTier = cand.Tier
				if !vendorComplete && !hasPMU && vendorTier == "hardware_pmu" {
					// Partial dispatch-only output (e.g. rocprofv3 --stats without counter config) is timeline tier.
					vendorTier = "timeline_tracer"
				}
				vendorBackend = cand.Backend
				vendorSummary = sum
				break
			}
		}
	} else if eff != "" && eff != "auto" && len(cfg.Base.Command) == 0 {
		fallbacks = append(fallbacks, fmt.Sprintf("backend %s needs profile_cmd to execute the candidate", eff))
	}

	// Run adapter/resident profile whenever vendor PMU was unavailable or incomplete (e.g. timeline-only
	// nsys / mcTracer / rocprofv3 --stats without register/spill/DRAM counters) so achieved GB/s,
	// PyTorch sub-kernel hotspot shares, and lowered-IR artifacts in CacheDir are harvested.
	var adapterBackend, adapterText string
	if (!vendorComplete || vendorSummary == "") && cfg.AdapterProfileFn != nil {
		b, txt, rsn := cfg.AdapterProfileFn()
		if strings.TrimSpace(txt) != "" {
			adapterBackend = b
			adapterText = strings.TrimSpace(txt)
		} else if rsn != "" && vendorSummary == "" {
			fallbacks = append(fallbacks, rsn)
		}
	}

	var extras []string
	if !vendorComplete {
		if ir := diagnoseLoweredIRDir(cfg.Base.Verifier, cfg.CacheDir); ir != "" {
			extras = append(extras, ir)
		}
	}
	if cyc := diagnoseCycleTraceDir(cfg.Base.Verifier, cfg.CacheDir); cyc != "" {
		extras = append(extras, cyc)
	}
	irSummary := strings.Join(extras, "\n")

	if vendorSummary == "" && adapterText == "" && irSummary == "" {
		reason := strings.Join(fallbacks, "; ")
		if reason == "" {
			reason = "no profiler backend, adapter profile_cmd, or lowered IR available"
		}
		return CascadeResult{
			TierUsed:    "none",
			BackendUsed: "none",
			Reason:      reason,
			Fallbacks:   fallbacks,
		}
	}

	tier := vendorTier
	var backends []string
	if vendorBackend != "" {
		backends = append(backends, vendorBackend)
	}
	if adapterText != "" {
		if tier == "" {
			tier = "compiler_static"
		} else if tier != "hardware_pmu" {
			tier += "+compiler_static"
		}
		ab := nonEmptyStr(adapterBackend, "adapter")
		if len(backends) == 0 || backends[len(backends)-1] != ab {
			backends = append(backends, ab)
		}
	}
	if irSummary != "" {
		if tier == "" {
			tier = "compiler_static"
		} else if !strings.Contains(tier, "compiler_static") && tier != "hardware_pmu" {
			tier += "+compiler_static"
		}
		backends = append(backends, "ir")
	}
	return composeCascadeResult(tier, strings.Join(backends, "+"), vendorSummary, adapterText, irSummary, fallbacks)
}

// HasMatchingVendorProfiler reports whether readiness (or an explicit vendor backend override)
// provides at least one external vendor profiler candidate for platformHint.
func HasMatchingVendorProfiler(pr probe.ProfilerReadiness, platformHint, explicit string) bool {
	eff := strings.ToLower(strings.TrimSpace(explicit))
	if eff == "resident" || eff == "none" {
		return false
	}
	return len(selectCascadeCandidates(pr, platformHint, eff)) > 0
}

func selectCascadeCandidates(pr probe.ProfilerReadiness, platformHint, explicit string) []probe.ProfilerCandidate {
	ordered := pr.OrderedCandidates(platformHint)
	if explicit == "" || explicit == "auto" {
		return ordered
	}
	var out []probe.ProfilerCandidate
	seen := make(map[string]bool)
	for _, c := range ordered {
		if c.Backend == explicit && !seen[c.Backend+":"+c.Binary] {
			out = append(out, c)
			seen[c.Backend+":"+c.Binary] = true
		}
	}
	// If explicit backend was requested (e.g. "ncu" or "rocprofv3") even when not pre-detected in
	// readiness dirs, try it once via bare binary name before falling back to remaining tiers.
	if len(out) == 0 {
		out = append(out, probe.ProfilerCandidate{
			Tier:    inferBackendTier(explicit),
			Backend: explicit,
			Binary:  explicit,
		})
	}
	for _, c := range ordered {
		if !seen[c.Backend+":"+c.Binary] {
			out = append(out, c)
			seen[c.Backend+":"+c.Binary] = true
		}
	}
	return out
}

func inferBackendTier(backend string) string {
	switch backend {
	case BackendNCU, BackendMcProfiler, BackendRocprofV3:
		return "hardware_pmu"
	case BackendNSys, BackendMcTracer:
		return "timeline_tracer"
	default:
		return "compiler_static"
	}
}

func composeCascadeResult(tier, backend, vendorSum, adapterTxt, irSum string, fallbacks []string) CascadeResult {
	var sections []string
	if vendorSum != "" {
		sections = append(sections, vendorSum)
	}
	if adapterTxt != "" {
		sections = append(sections, adapterTxt)
	}
	if irSum != "" {
		sections = append(sections, irSum)
	}
	if len(fallbacks) > 0 && tier != "hardware_pmu" {
		sections = append(sections, "degraded_from: "+fallbacks[0])
	}
	summary := PrependBottleneckRatioPrescription(strings.Join(sections, "\n"), backend)
	return CascadeResult{
		TierUsed:    tier,
		BackendUsed: backend,
		Summary:     summary,
		Fallbacks:   fallbacks,
	}
}

var (
	reRatioCompute = regexp.MustCompile(`(?i)\b(?:compute_pct|compute_issue_pct|compute)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*%`)
	reRatioMemory  = regexp.MustCompile(`(?i)\b(?:memory_pct|gmem_wait|gvm_wait_pct|dram_pct)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*%`)
	reRatioSpill   = regexp.MustCompile(`(?i)\bspill(?:_bytes|_op_count)?\s*[:=]\s*([1-9][0-9]*)`)
	reRatioShmem   = regexp.MustCompile(`(?i)\bshmem_wait\b(?:\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*%?)?`)
)

func hasActiveShmemWait(summary string) bool {
	for _, m := range reRatioShmem.FindAllStringSubmatch(summary, -1) {
		if len(m) < 2 || m[1] == "" {
			return true
		}
		var v float64
		if _, err := fmt.Sscanf(m[1], "%f", &v); err == nil && v > 0 {
			return true
		}
	}
	return false
}

// PrependBottleneckRatioPrescription folds raw profiler percentages/spills into a single
// actionable top-line prescription modelled after KernelForge's wait/MFMA triage table.
func PrependBottleneckRatioPrescription(summary, archHint string) string {
	trimmed := strings.TrimSpace(summary)
	if trimmed == "" || strings.HasPrefix(trimmed, "[prescription:") {
		return trimmed
	}
	low := strings.ToLower(trimmed)
	if reRatioSpill.MatchString(trimmed) || strings.Contains(low, "register_spill") || strings.Contains(low, "stack spill") {
		return "[prescription: SPILL_CLIFF] eliminate register/local spills first (tile reduction/K loops dynamically to shorten live ranges, cut tile/regs; avoid full loop unrolling / tl.static_range) before tuning memory\n" + trimmed
	}
	if strings.Contains(low, "c600_onchip_l2_wsm_bound") || strings.Contains(low, "bank_conflict") || hasActiveShmemWait(trimmed) {
		return "[prescription: ONCHIP_WSM_L2 ratio=5..10] pad WSM/LDS banks, widen gvmcnt wait distance, or use Direct Fragment Load\n" + trimmed
	}
	compMatch := reRatioCompute.FindStringSubmatch(trimmed)
	memMatch := reRatioMemory.FindStringSubmatch(trimmed)
	if len(compMatch) == 2 && len(memMatch) == 2 {
		var comp, mem float64
		_, errC := fmt.Sscanf(compMatch[1], "%f", &comp)
		_, errM := fmt.Sscanf(memMatch[1], "%f", &mem)
		if errC == nil && errM == nil && comp > 0 {
			ratio := (mem / comp) * 10.0
			switch {
			case ratio < 5.0:
				return fmt.Sprintf("[prescription: COMPUTE_BOUND ratio=%.1f<5] reduce MMA/VALU count, rebalance warp M/N tile aspect (%s)\n%s", ratio, nonEmptyStr(archHint, "target"), trimmed)
			case ratio <= 10.0:
				return fmt.Sprintf("[prescription: ONCHIP_WSM_L2 ratio=%.1f=5..10] inspect LDS/WSM bank conflicts, VMEM stalls, and gvmcnt distance\n%s", ratio, trimmed)
			default:
				return fmt.Sprintf("[prescription: MEMORY_BOUND ratio=%.1f>10] vectorize 128-bit loads, keep WSM<=32KiB for 2-CTA residency, align fast CTA axis to L2\n%s", ratio, trimmed)
			}
		}
	}
	return trimmed
}

// diagnoseLoweredIRDir diagnoses lowered compiler IR files in cacheDir and summarizes up to four representative entries.
func diagnoseLoweredIRDir(verifier *verify.Client, cacheDir string) string {
	if verifier == nil || strings.TrimSpace(cacheDir) == "" {
		return ""
	}
	info, err := os.Stat(cacheDir)
	if err != nil || !info.IsDir() {
		return ""
	}
	type irFile struct {
		path string
		hint string
		prio int
		size int64
	}
	var found []irFile
	_ = filepath.WalkDir(cacheDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() {
			return nil
		}
		hint, prio, ok := classifyIRPath(path)
		if !ok {
			return nil
		}
		st, serr := d.Info()
		if serr != nil || st.Size() == 0 || st.Size() > 4*1024*1024 {
			return nil
		}
		found = append(found, irFile{path: path, hint: hint, prio: prio, size: st.Size()})
		return nil
	})
	if len(found) == 0 {
		return ""
	}
	sort.SliceStable(found, func(i, j int) bool {
		if found[i].prio != found[j].prio {
			return found[i].prio < found[j].prio
		}
		if found[i].size != found[j].size {
			return found[i].size > found[j].size
		}
		return found[i].path < found[j].path
	})
	type diagEntry struct {
		base   string
		prio   int
		spills int
		ops    int
		line   string
	}
	bestByStem := make(map[string]diagEntry)
	for _, f := range found {
		raw, rerr := os.ReadFile(f.path)
		if rerr != nil {
			continue
		}
		rep, derr := verifier.DiagnoseIR(string(raw), f.hint)
		if derr != nil || strings.TrimSpace(rep.Summary) == "" || (rep.TotalOps == 0 && rep.SpillOpCount == 0) {
			continue
		}
		base := filepath.Base(f.path)
		stem := irKernelStem(base)
		line := fmt.Sprintf("static_ir[%s]: %s", base, strings.TrimSpace(rep.Summary))
		if len(rep.Hints) > 0 {
			line += " | hints: " + strings.Join(rep.Hints[:min(2, len(rep.Hints))], "; ")
		}
		cand := diagEntry{
			base:   base,
			prio:   f.prio,
			spills: rep.SpillOpCount,
			ops:    rep.TotalOps,
			line:   line,
		}
		prev, exists := bestByStem[stem]
		if !exists ||
			cand.spills > prev.spills ||
			(cand.spills == prev.spills && cand.prio < prev.prio) ||
			(cand.spills == prev.spills && cand.prio == prev.prio && cand.ops > prev.ops) {
			bestByStem[stem] = cand
		}
	}
	if len(bestByStem) == 0 {
		return ""
	}
	entries := make([]diagEntry, 0, len(bestByStem))
	for _, e := range bestByStem {
		entries = append(entries, e)
	}
	sort.SliceStable(entries, func(i, j int) bool {
		if entries[i].spills != entries[j].spills {
			return entries[i].spills > entries[j].spills
		}
		if entries[i].prio != entries[j].prio {
			return entries[i].prio < entries[j].prio
		}
		if entries[i].ops != entries[j].ops {
			return entries[i].ops > entries[j].ops
		}
		return entries[i].base < entries[j].base
	})
	var parts []string
	for _, e := range entries {
		if len(parts) >= 2 && e.spills == 0 {
			break
		}
		if len(parts) >= 4 {
			break
		}
		parts = append(parts, e.line)
	}
	return strings.Join(parts, "\n")
}

func irKernelStem(base string) string {
	low := strings.ToLower(base)
	for _, suf := range []string{".maca_asm", ".dlink-asm", ".maca.s", ".amdgcn", ".ptx", ".ttgir", ".ir"} {
		if strings.HasSuffix(low, suf) {
			return strings.TrimSpace(base[:len(base)-len(suf)])
		}
	}
	return base
}

func classifyIRPath(path string) (hint string, prio int, ok bool) {
	base := strings.ToLower(filepath.Base(path))
	switch {
	case strings.HasSuffix(base, ".maca_asm") || strings.HasSuffix(base, ".dlink-asm") || strings.HasSuffix(base, ".maca.s") || strings.Contains(base, "dlink"):
		return "maca_asm", 1, true
	case strings.HasSuffix(base, ".amdgcn"):
		return "amdgcn", 1, true
	case strings.HasSuffix(base, ".ptx"):
		return "ptx", 1, true
	case base == "lowered.ir":
		return "auto", 2, true
	case strings.HasSuffix(base, ".ttgir"):
		return "ttgir", 3, true
	default:
		return "", 99, false
	}
}

func compactStr(raw string) string {
	s := strings.Join(strings.Fields(raw), " ")
	if len(s) > 180 {
		return s[:180] + "..."
	}
	return s
}

func nonEmptyStr(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

func findDistinctZoomInPair(candidates []probe.ProfilerCandidate) (pmuIdx, tracerIdx int) {
	pmuIdx, tracerIdx = -1, -1
	for i, c := range candidates {
		if c.Tier == "hardware_pmu" && pmuIdx < 0 {
			pmuIdx = i
		}
	}
	if pmuIdx < 0 {
		return -1, -1
	}
	for i, c := range candidates {
		if c.Tier == "timeline_tracer" && c.Backend != candidates[pmuIdx].Backend {
			tracerIdx = i
			break
		}
	}
	if tracerIdx < 0 {
		return -1, -1
	}
	return pmuIdx, tracerIdx
}

var kernelIdentRe = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*$`)

func sanitizeKernelFilter(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if idx := strings.IndexByte(s, '('); idx >= 0 {
		s = s[:idx]
	}
	if idx := strings.IndexByte(s, '<'); idx >= 0 {
		s = s[:idx]
	}
	s = strings.TrimSpace(s)
	if fields := strings.Fields(s); len(fields) > 0 {
		s = fields[len(fields)-1]
	}
	if idx := strings.LastIndex(s, "::"); idx >= 0 {
		s = s[idx+2:]
	}
	stem := kernelIdentRe.FindString(s)
	if len(stem) < 3 {
		return ""
	}
	return stem
}

func metricFloat(m map[string]any, key string) float64 {
	if m == nil {
		return 0
	}
	switch v := m[key].(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	case int:
		return float64(v)
	case int64:
		return float64(v)
	default:
		return 0
	}
}

func metricInt(m map[string]any, key string) int {
	return int(metricFloat(m, key))
}

func diagnoseCycleTraceDir(verifier *verify.Client, cacheDir string) string {
	if verifier == nil || strings.TrimSpace(cacheDir) == "" {
		return ""
	}
	var parts []string
	stagePath := filepath.Join(cacheDir, "stage_trace.json")
	if _, err := os.Stat(stagePath); err == nil {
		if rep, serr := LoadAndAlignStageTrace(verifier, stagePath); serr == nil && rep != nil {
			line := fmt.Sprintf("cycle_trace[stage_trace.json]: span=%.1fus", rep.SpanUs)
			if rep.EffectiveClockMHz != nil {
				line += fmt.Sprintf(", eff_clock=%.1fMHz", *rep.EffectiveClockMHz)
			}
			if len(rep.TopBlockers) > 0 {
				line += "; " + formatStageTraceLever(rep.TopBlockers[0])
			}
			parts = append(parts, line)
		}
	}
	phasePath := filepath.Join(cacheDir, "phase_cycles.json")
	if raw, err := os.ReadFile(phasePath); err == nil {
		var doc map[string]any
		if json.Unmarshal(raw, &doc) == nil {
			gmemWait, okG := mcprofNumeric(doc, "gvm_wait_pct", "gmem_wait_pct", "phase_gmem_wait_pct")
			shmemWait, okS := mcprofNumeric(doc, "bsm_wait_pct", "shmem_wait_pct", "phase_shmem_wait_pct")
			compPct, _ := mcprofNumeric(doc, "compute_issue_pct")
			epiPct, _ := mcprofNumeric(doc, "epilogue_pct")
			totalCyc, _ := mcprofNumeric(doc, "total_cycles")
			if okG || okS {
				rawMetrics := map[string]float64{}
				if okG {
					rawMetrics["phase_gmem_wait_pct"] = gmemWait
				}
				if okS && shmemWait > 0 {
					rawMetrics["phase_shmem_wait_pct"] = shmemWait
				}
				line := fmt.Sprintf("cycle_trace[phase_cycles.json]: total=%.0fcyc", totalCyc)
				if okG {
					line += fmt.Sprintf(" gmem_wait=%.1f%%", gmemWait)
				}
				if okS && shmemWait > 0 {
					line += fmt.Sprintf(" shmem_wait=%.1f%%", shmemWait)
				}
				line += fmt.Sprintf(" compute=%.1f%% epilogue=%.1f%%", compPct, epiPct)
				if arep, aerr := verifier.AnalyzeProfile(verify.ProfileAnalyzeRequest{
					Backend: "custom",
					Kernels: []verify.ProfileKernelInput{{
						Name:       "phase_cycles",
						RawMetrics: rawMetrics,
					}},
				}); aerr == nil && len(arep.Kernels) > 0 && len(arep.Kernels[0].RecommendedLevers) > 0 {
					line += " | levers: " + strings.Join(arep.Kernels[0].RecommendedLevers, "; ")
				}
				parts = append(parts, line)
			}
		}
	}
	return strings.Join(parts, "\n")
}
