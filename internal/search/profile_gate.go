package search

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

type profileGateFacts struct {
	verdict             string
	weightedSolPct      float64
	physicalRooflinePct float64
	hasPhysicalRoofline bool
	nSpills             int
	dominantBound       string
}

func extractProfileGateFacts(resultJSON string) profileGateFacts {
	var raw struct {
		Verdict             string   `json:"verdict"`
		WeightedSolPct      float64  `json:"weighted_sol_pct"`
		WeightedSol         float64  `json:"weighted_sol"`
		PhysicalRooflinePct *float64 `json:"physical_roofline_pct"`
		Buckets             []struct {
			PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
			Cases               []int   `json:"cases"`
		} `json:"buckets"`
		NSpills       int    `json:"n_spills"`
		DominantBound string `json:"dominant_bound"`
	}
	if strings.TrimSpace(resultJSON) != "" {
		_ = json.Unmarshal([]byte(resultJSON), &raw)
	}
	sol := raw.WeightedSolPct
	if sol <= 0 && raw.WeightedSol > 0 {
		sol = raw.WeightedSol * 100.0
	}
	phys := 0.0
	hasPhys := false
	if raw.PhysicalRooflinePct != nil && *raw.PhysicalRooflinePct > 0 {
		phys = *raw.PhysicalRooflinePct
		hasPhys = true
	} else {
		var wSum float64
		var wTotal float64
		for _, b := range raw.Buckets {
			if b.PhysicalRooflinePct <= 0 {
				continue
			}
			w := float64(len(b.Cases))
			if w <= 0 {
				w = 1
			}
			wSum += b.PhysicalRooflinePct * w
			wTotal += w
		}
		if wTotal > 0 {
			phys = wSum / wTotal
			hasPhys = true
		}
	}
	return profileGateFacts{
		verdict:             strings.ToUpper(strings.TrimSpace(raw.Verdict)),
		weightedSolPct:      sol,
		physicalRooflinePct: phys,
		hasPhysicalRoofline: hasPhys,
		nSpills:             raw.NSpills,
		dominantBound:       strings.ToUpper(strings.TrimSpace(raw.DominantBound)),
	}
}

func isMACAPlatformHint(hint string) bool {
	low := strings.ToLower(strings.TrimSpace(hint))
	for _, tok := range []string{"maca", "metax", "xcore", "c600", "c500", "mx-smi"} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

// gateAutoProfilerBackend restricts automatic external vendor profiler runs (ncu/nsys/mcProfiler/
// mcTracer) when static/runtime telemetry already diagnoses the bottleneck or when C600/MACA
// multi-pass replay budgets would be wasteful. Explicit non-"auto" overrides always pass through.
func gateAutoProfilerBackend(requestedBackend, platformHint string, sub store.Submission, priorVendorProfiles int, isStagnationPivot bool) (effectiveBackend, gateNote string) {
	eff := strings.ToLower(strings.TrimSpace(requestedBackend))
	if eff != "" && eff != "auto" {
		return eff, ""
	}
	return gateAutoProfilerFacts(platformHint, extractProfileGateFacts(sub.ResultJSON), priorVendorProfiles, isStagnationPivot)
}

func gateAutoProfilerFacts(platformHint string, facts profileGateFacts, priorVendorProfiles int, isStagnationPivot bool) (effectiveBackend, gateNote string) {
	if facts.hasPhysicalRoofline {
		if facts.physicalRooflinePct >= 85.0 {
			return "resident", fmt.Sprintf("profile_gate: skipped external vendor profiler (physical_roofline=%.1f%% >= 85%%; using fast resident+static_ir)", facts.physicalRooflinePct)
		}
	} else if facts.weightedSolPct >= 85.0 {
		return "resident", fmt.Sprintf("profile_gate: skipped external vendor profiler (weighted_sol=%.1f%% >= 85%%; using fast resident+static_ir)", facts.weightedSolPct)
	}
	if facts.nSpills > 0 || facts.dominantBound == "REGISTER_OR_SRAM_SPILL" {
		return "resident", fmt.Sprintf("profile_gate: skipped external vendor profiler (n_spills=%d already diagnosed statically; using fast resident+static_ir)", facts.nSpills)
	}
	isMACA := isMACAPlatformHint(platformHint)
	maxVendor := 2
	if isMACA {
		maxVendor = 1
		if facts.verdict != "GAIN" && facts.verdict != "PASS_FASTER" && !isStagnationPivot {
			return "resident", "profile_gate: C600 multi-pass guard skipped external mcProfiler on non-gain turn; using fast resident+dlink-asm"
		}
	}
	if priorVendorProfiles >= maxVendor && !isStagnationPivot {
		return "resident", fmt.Sprintf("profile_gate: external vendor profiler budget (%d/%d) reached; using fast resident+static_ir", priorVendorProfiles, maxVendor)
	}
	return "auto", ""
}

// countPriorVendorProfiles counts cached profiles in campaignDir/profiles produced by external
// vendor profilers (ncu, nsys, mcprofiler, mctracer, rocprofv3).
func countPriorVendorProfiles(campaignDir string) int {
	if strings.TrimSpace(campaignDir) == "" {
		return 0
	}
	entries, err := os.ReadDir(filepath.Join(campaignDir, "profiles"))
	if err != nil {
		return 0
	}
	count := 0
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if !strings.HasSuffix(name, ".txt") || strings.HasPrefix(name, "pending-") {
			continue
		}
		raw, rerr := os.ReadFile(filepath.Join(campaignDir, "profiles", name))
		if rerr != nil {
			continue
		}
		head := strings.ToLower(strings.TrimSpace(string(raw)))
		if !strings.HasPrefix(head, "[") {
			continue
		}
		end := strings.IndexByte(head, ']')
		if end <= 1 || end > 80 {
			continue
		}
		tag := head[1:end]
		if strings.Contains(tag, "ncu") || strings.Contains(tag, "nsys") ||
			strings.Contains(tag, "mcprofiler") || strings.Contains(tag, "mctracer") ||
			strings.Contains(tag, "rocprofv3") {
			count++
		}
	}
	return count
}
