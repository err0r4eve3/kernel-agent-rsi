package search

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func hadImmediatePriorT0Reject(s store.Submission, allSubs []store.Submission) bool {
	idx := slices.IndexFunc(allSubs, func(x store.Submission) bool { return x.ID == s.ID })
	if idx < 0 {
		idx = len(allSubs)
	}
	for i := idx - 1; i >= 0; i-- {
		if allSubs[i].Purpose == store.PurposeConfirm {
			continue
		}
		return allSubs[i].ZeroGPUT0
	}
	return false
}

func hasSubmissionOccupancyCliff(s store.Submission) bool {
	var doc struct {
		OccupancyCliff string `json:"occupancy_cliff"`
	}
	return json.Unmarshal([]byte(s.ResultJSON), &doc) == nil && strings.TrimSpace(doc.OccupancyCliff) != ""
}

// throttleKnobSweepHint emits at most one zero-LLM knob sweep hint per structural GAIN champion when
// the winning kernel has 0 spills and discoverable tunable compile/launch knobs.
func throttleKnobSweepHint(o *openCampaign, s store.Submission, hasSpill bool, budget CampaignBudget) string {
	if o == nil || hasSpill || budget.Exhausted || budget.TooLateToScore || s.Purpose != campaign.PurposeScore || resultVerdict(s) != "GAIN" {
		return ""
	}
	srcPath := o.SourcePath(s.SourceSHA256, nonEmpty(s.SourceExt, filepath.Ext(o.baseline)))
	srcBytes, err := os.ReadFile(srcPath)
	if err != nil || len(patch.DiscoverKnobs(string(srcBytes))) == 0 {
		return ""
	}
	wmPath := filepath.Join(o.Dir, "hint_watermarks.json")
	wm := make(map[string]watermarkEntry)
	if b, rerr := os.ReadFile(wmPath); rerr == nil {
		_ = json.Unmarshal(b, &wm)
	}
	key := "sweep_knobs:" + s.ID
	if wm[key].Step > 0 {
		return ""
	}
	wm[key] = watermarkEntry{LastCount: 1, Step: 1}
	if b, merr := json.Marshal(wm); merr == nil {
		if werr := proc.WriteFileAtomic(wmPath, b, 0o644); werr != nil {
			fmt.Fprintf(os.Stderr, "warning: write hint watermarks %s: %v\n", wmPath, werr)
		}
	}
	return fmt.Sprintf(
		"New champion %s has tunable compile/launch knobs and 0 register spills. Sweep tile/warp knobs without spending LLM turns on demand: campaign_sweep(parent=%q, mode=\"knobs\", promote=true)",
		s.ID, s.ID,
	)
}

func findCachedIRForSHA(campaignDir, sha string) string {
	if campaignDir == "" || sha == "" {
		return ""
	}
	shared := filepath.Join(campaignDir, "eval", "shared-caches")
	short := sha
	if len(short) > 16 {
		short = short[:16]
	}
	if p := profiler.BestIRFile(filepath.Join(shared, "cache-"+short)); p != "" {
		return p
	}
	if len(sha) > 16 {
		return profiler.BestIRFile(filepath.Join(shared, "cache-"+sha))
	}
	return ""
}

// stageTraceHeader finds the tracing header next to the running program, or gives "" where only the program is
// installed. A hint must not name a file that the agent cannot open.
func stageTraceHeader() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	if r, rerr := filepath.EvalSymlinks(exe); rerr == nil {
		exe = r
	}
	hdr := filepath.Join(filepath.Dir(exe), "..", "examples", "profilers", "karsi_stage_trace.h")
	if _, err := os.Stat(hdr); err != nil {
		return ""
	}
	return hdr
}

func hasStageTraceArtifact(campaignDir, candSHA string) bool {
	if campaignDir == "" || candSHA == "" {
		return false
	}
	short := candSHA
	if len(short) > 16 {
		short = short[:16]
	}
	cacheDir := filepath.Join(campaignDir, "eval", "shared-caches", "cache-"+short)
	for _, name := range []string{"stage_trace.json", "phase_cycles.json"} {
		if _, err := os.Stat(filepath.Join(cacheDir, name)); err == nil {
			return true
		}
	}
	return false
}

func extractProfileTierBadge(prof string) string {
	if idx := strings.Index(prof, "tier="); idx >= 0 {
		rest := prof[idx+len("tier="):]
		for i, r := range rest {
			if r == ' ' || r == ']' || r == '\n' || r == ';' {
				return rest[:i]
			}
		}
		return rest
	}
	firstLine := prof
	if nl := strings.IndexByte(prof, '\n'); nl >= 0 {
		firstLine = prof[:nl]
	}
	if lb := strings.IndexByte(firstLine, '['); lb >= 0 {
		if rb := strings.IndexByte(firstLine[lb:], ']'); rb > 1 {
			b := strings.ToLower(firstLine[lb+1 : lb+rb])
			switch {
			case strings.Contains(b, "ncu") || strings.Contains(b, "mcprofiler"):
				return "hardware_pmu"
			case strings.Contains(b, "nsys") || strings.Contains(b, "mctracer") || strings.Contains(b, "rocprofv3"):
				if strings.Contains(b, "+") {
					return "timeline_tracer+compiler_static"
				}
				return "timeline_tracer"
			default:
				return "compiler_static"
			}
		}
	}
	return ""
}
