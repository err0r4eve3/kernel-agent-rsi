package search

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
)

// dropoutSuffix marks the pruned variant of a candidate.
const dropoutSuffix = "-dropout"

// prunedFrom returns the candidate that a pruned variant was made from, or "" for any other ID.
func prunedFrom(id string) string {
	if orig, ok := strings.CutSuffix(id, dropoutSuffix); ok {
		return orig
	}
	return ""
}

// FinalAblation reports what the ablation before the final re-test did, or why it did nothing.
type FinalAblation struct {
	Candidate     string            `json:"candidate"`
	Against       string            `json:"against,omitempty"` // the source whose differences were tried one by one
	Skipped       string            `json:"skipped,omitempty"`
	Hunks         int               `json:"hunks,omitempty"`
	Removed       int               `json:"removed"`
	Undone        string            `json:"undone,omitempty"`          // why the original was kept after all
	NoiseFloorPct float64           `json:"noise_floor_pct,omitempty"` // difference between two runs of the same code
	Details       []HunkAttribution `json:"details,omitempty"`
}

// diffHunk is one contiguous line range where candidate differs from parent.
type diffHunk struct {
	pStart, pEnd int
	cStart, cEnd int
}

// computeDiffHunks finds contiguous differing line ranges between parent and candidate.
// Uses a lightweight LCS-aligned line diff suitable for kernel files.
func computeDiffHunks(parentSrc, candSrc string) ([]string, []string, []diffHunk) {
	pLines := strings.Split(parentSrc, "\n")
	cLines := strings.Split(candSrc, "\n")
	n, m := len(pLines), len(cLines)
	if n == 0 && m == 0 {
		return pLines, cLines, nil
	}
	// Guard against huge files.
	if n > maxDropoutLines || m > maxDropoutLines {
		return pLines, cLines, nil
	}
	dp := make([][]int, n+1)
	for i := range dp {
		dp[i] = make([]int, m+1)
	}
	for i := n - 1; i >= 0; i-- {
		for j := m - 1; j >= 0; j-- {
			if pLines[i] == cLines[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}
	var hunks []diffHunk
	i, j := 0, 0
	for i < n || j < m {
		if i < n && j < m && pLines[i] == cLines[j] {
			i++
			j++
			continue
		}
		ps, cs := i, j
		for i < n || j < m {
			if i < n && j < m && pLines[i] == cLines[j] {
				break
			}
			if i < n && (j == m || dp[i+1][j] >= dp[i][j+1]) {
				i++
			} else if j < m {
				j++
			}
		}
		hunks = append(hunks, diffHunk{pStart: ps, pEnd: i, cStart: cs, cEnd: j})
	}
	return pLines, cLines, hunks
}

// revertHunk rebuilds candidate source with one diff hunk reverted to parent lines.
func revertHunk(pLines, cLines []string, h diffHunk) string {
	var out []string
	out = append(out, cLines[:h.cStart]...)
	out = append(out, pLines[h.pStart:h.pEnd]...)
	out = append(out, cLines[h.cEnd:]...)
	return strings.Join(out, "\n")
}

// dropoutTolerancePct is the slowdown that a shorter kernel may cost.
const dropoutTolerancePct = 0.5

const (
	maxDropoutLines = 800 // the line diff is quadratic
	maxDropoutHunks = 8   // each hunk costs one T1 screen
)

// dropoutT1Gain screens a source at T1. Every variant goes through here, so their gains are comparable
// with each other, but not with a T2 gain. A partial or failed screen has no gain.
func (r *optimizeRun) dropoutT1Gain(ctx context.Context, id, path, family string) (float64, bool) {
	scfg := r.screenConfig(id, path, family)
	scfg.T1Only = true
	scfg.MemoryStore = nil
	rep, err := r.screen(ctx, scfg)
	if err != nil || !rep.Passed || rep.ErrorStage != "" || len(rep.T1Summary) != len(r.cfg.Cases) {
		return 0, false
	}
	return funnel.WeightedT1GainPctWithMode(rep.T1Summary, r.cfg.CaseWeights, r.cfg.ObjectiveMode), true
}

// notSlowerThan times a pruned kernel directly against the original in fresh paired processes. T1 only
// proposes what to drop: a single short run cannot see a loss of a few percent. With dropoutHarmfulOnly the
// pruned kernel has to be faster.
func (r *optimizeRun) notSlowerThan(ctx context.Context, original *Candidate, prunedPath string) bool {
	if r.cfg.T1Resident != nil {
		// Release the T1 resident worker's cached GPU tensors/allocator pool before spawning isolated
		// paired subprocesses (matching confirmChampion's VRAM isolation invariant).
		_ = r.cfg.T1Resident.Close()
	}
	id := "dropout-" + original.ID + "-paired"
	scfg := r.screenConfig(id, prunedPath, original.Family)
	scfg.ControlPath = original.SourcePath
	scfg.MemoryStore = nil // the control is not the root, so the result is no experience
	scfg.T1Resident = nil
	scfg.ResidentT2 = false
	scfg.T1PruneMaxRegressionPct = 0
	scfg.AdaptiveT2 = false
	scfg.ResultCacheFile = ""
	scfg.PromotionRule = funnel.RuleStrict
	rep, err := r.screen(ctx, scfg)
	if err != nil {
		return false
	}
	if rep.ErrorStage == "identical_binary" {
		return !r.cfg.dropoutHarmfulOnly
	}
	agg := rep.Aggregate
	if r.cfg.dropoutHarmfulOnly { // what was removed did harm, so the rest has to win
		return agg != nil && rep.Passed && trustedTiming(rep) && agg.GainPct >= dropoutTolerancePct
	}
	return agg != nil && trustedTiming(rep) && !agg.HasBad && !agg.HasRegression && !agg.HasNoisy && agg.GainPct >= -dropoutTolerancePct
}

// runOptimizationDropout ablates each independent diff hunk between best and its parent. A hunk is
// dropped when T1 sees no loss without it, and the result replaces best only when a paired timing
// against best shows no loss either.
func (r *optimizeRun) runOptimizationDropout(ctx context.Context, best *Candidate) (*Candidate, bool) {
	if best == nil || best.ID == "root" || r.cfg.Adapter == nil || r.cfg.Verifier == nil {
		return nil, false
	}
	// One ablation per candidate: a pruned variant is final, also when an earlier run made it.
	if strings.HasSuffix(best.ID, dropoutSuffix) || r.arch.byID[best.ID+dropoutSuffix] != nil {
		return nil, false
	}
	note := &FinalAblation{Candidate: best.ID}
	r.finalAblation = note
	parentNode := r.arch.byID[best.ParentID]
	parentSrc := string(r.ctrlRaw)
	if parentNode != nil && parentNode.ID != "root" {
		if b, err := os.ReadFile(parentNode.SourcePath); err == nil {
			parentSrc = string(b)
		}
	}
	candBytes, err := os.ReadFile(best.SourcePath)
	if err != nil {
		note.Skipped = "the source is unreadable: " + err.Error()
		return nil, false
	}
	candSrc := string(candBytes)
	note.Against = nonEmpty(best.ParentID, "root")
	pLines, cLines, hunks := computeDiffHunks(parentSrc, candSrc)
	if r.cfg.dropoutHarmfulOnly {
		// Only the difference to the baseline shows a change that a later one made useless.
		if p, c, h := computeDiffHunks(string(r.ctrlRaw), candSrc); len(h) >= 2 && len(h) <= maxDropoutHunks {
			parentSrc, pLines, cLines, hunks, note.Against = string(r.ctrlRaw), p, c, h, "root"
		}
	}
	note.Hunks = len(hunks)
	switch {
	case max(len(pLines), len(cLines)) > maxDropoutLines:
		note.Skipped = fmt.Sprintf("a source is longer than %d lines", maxDropoutLines)
	case len(hunks) < 2:
		note.Skipped = "fewer than 2 separate changes"
	case len(hunks) > maxDropoutHunks:
		note.Skipped = fmt.Sprintf("%d separate changes, more than %d", len(hunks), maxDropoutHunks)
	}
	if note.Skipped != "" {
		return nil, false
	}
	currentSrc := candSrc
	refGain, ok := r.dropoutT1Gain(ctx, "dropout-"+best.ID+"-ref", best.SourcePath, best.Family)
	if !ok {
		note.Skipped = "the short timing of the unchanged candidate failed"
		return nil, false
	}
	needGain := -dropoutTolerancePct
	if r.cfg.dropoutHarmfulOnly {
		twin, ok := r.dropoutT1Gain(ctx, "dropout-"+best.ID+"-twin", best.SourcePath, best.Family)
		if !ok {
			note.Skipped = "the second timing of the unchanged candidate failed"
			return nil, false
		}
		note.NoiseFloorPct = round3(math.Abs(twin - refGain))
		needGain = max(dropoutTolerancePct, note.NoiseFloorPct)
		refGain = (refGain + twin) / 2
	}
	dropped := 0
	defer func() { note.Removed, note.Details = dropped, r.sum.DropoutHunks }()
	hunkAttrs := make([]HunkAttribution, len(hunks))
	for idx, h := range hunks {
		excerpt := ""
		for k := h.cStart; k < h.cEnd && k < len(cLines); k++ {
			if s := strings.TrimSpace(cLines[k]); s != "" {
				if len(s) > 60 {
					s = s[:57] + "..."
				}
				excerpt = s
				break
			}
		}
		hunkAttrs[idx] = HunkAttribution{
			HunkIndex:      idx,
			ParentLines:    [2]int{h.pStart, h.pEnd},
			CandidateLines: [2]int{h.cStart, h.cEnd},
			Excerpt:        excerpt,
			Kept:           true,
			Unmeasured:     "the budget ended first",
		}
	}
	measured := func(idx int, gain float64) {
		gain = round3(gain)
		hunkAttrs[idx].MarginalGainPct, hunkAttrs[idx].Unmeasured = &gain, ""
	}
	for idx := len(hunks) - 1; idx >= 0; idx-- {
		if ctx.Err() != nil {
			break
		}
		pLinesCur, cLinesCur, hunksCur := computeDiffHunks(parentSrc, currentSrc)
		if idx >= len(hunksCur) {
			hunkAttrs[idx].Unmeasured = "an earlier removal merged this change with another"
			continue
		}
		trialSrc := revertHunk(pLinesCur, cLinesCur, hunksCur[idx])
		if trialSrc == currentSrc {
			hunkAttrs[idx].Unmeasured = "removing it does not change the source"
			continue
		}
		if trialSrc == parentSrc {
			measured(idx, refGain)
			continue
		}
		trialPath := filepath.Join(r.outDir, fmt.Sprintf("dropout-%s-h%d%s", best.ID, idx, r.ext))
		if werr := os.WriteFile(trialPath, []byte(trialSrc), 0o644); werr != nil {
			hunkAttrs[idx].Unmeasured = "the trial source could not be written"
			continue
		}
		t1Gain, ok := r.dropoutT1Gain(ctx, fmt.Sprintf("dropout-%s-h%d", best.ID, idx), trialPath, best.Family)
		if !ok {
			hunkAttrs[idx].Unmeasured = "the kernel without it failed to compile, check or time"
		} else {
			measured(idx, refGain-t1Gain)
			drop := t1Gain >= refGain+needGain
			if drop && r.cfg.dropoutHarmfulOnly { // one lucky run must not remove a neutral change
				again, ok := r.dropoutT1Gain(ctx, fmt.Sprintf("dropout-%s-h%d-again", best.ID, idx), trialPath, best.Family)
				t1Gain = min(t1Gain, again)
				drop = ok && t1Gain >= refGain+needGain
			}
			if drop {
				currentSrc = trialSrc
				hunkAttrs[idx].Kept = false
				dropped++
				if r.cfg.dropoutHarmfulOnly {
					refGain = t1Gain // the next hunk must improve on what is left
				}
			}
		}
	}
	if dropped == 0 {
		_ = pLines
		r.mu.Lock()
		r.sum.DropoutHunks = hunkAttrs
		r.mu.Unlock()
		r.appendAttribution(ctx, AttributionRecord{
			Kind:         "dropout",
			StepID:       best.ID + dropoutSuffix,
			ParentID:     best.ParentID,
			MechanismTag: best.Family,
			Verdict:      fmt.Sprintf("DROPPED_0_OF_%d", len(hunks)),
			Valid:        true,
			HunkCount:    len(hunks),
			Hunks:        hunkAttrs,
		})
		return nil, false
	}
	outPath := filepath.Join(r.outDir, fmt.Sprintf("%s-dropout%s", best.ID, r.ext))
	if err := os.WriteFile(outPath, []byte(currentSrc), 0o644); err != nil {
		return nil, false
	}
	if !r.notSlowerThan(ctx, best, outPath) {
		dropped = 0
		for i := range hunkAttrs {
			hunkAttrs[i].Kept = true
		}
		r.mu.Lock()
		r.sum.DropoutHunks = hunkAttrs
		r.mu.Unlock()
		r.appendAttribution(ctx, AttributionRecord{
			Kind:         "dropout",
			StepID:       best.ID + dropoutSuffix,
			ParentID:     best.ParentID,
			MechanismTag: best.Family,
			Verdict:      "PAIRED_REJECTED_KEPT_ALL",
			Valid:        false,
			HunkCount:    len(hunks),
			Hunks:        hunkAttrs,
		})
		return nil, false
	}
	r.mu.Lock()
	r.sum.DropoutHunks = hunkAttrs
	r.mu.Unlock()
	r.appendAttribution(ctx, AttributionRecord{
		Kind:         "dropout",
		StepID:       best.ID + dropoutSuffix,
		ParentID:     best.ParentID,
		MechanismTag: best.Family,
		Verdict:      fmt.Sprintf("DROPPED_%d_OF_%d", dropped, len(hunks)),
		Valid:        true,
		HunkCount:    len(hunks),
		Hunks:        hunkAttrs,
	})
	pruned := *best
	pruned.ID = best.ID + dropoutSuffix
	pruned.SourcePath = outPath
	pruned.SourceHash = hashContent(currentSrc)
	pruned.Confirmed = nil
	pruned.EpisodeID = "" // the episode measured the original
	r.mu.Lock()
	r.arch.Record(pruned, currentSrc)
	stored := r.arch.byID[pruned.ID]
	r.mu.Unlock()
	return stored, stored != nil
}
