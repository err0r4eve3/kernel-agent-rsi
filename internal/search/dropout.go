package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
)

// dropoutSuffix marks the pruned variant of a candidate.
const dropoutSuffix = "-dropout"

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
	if n > 800 || m > 800 {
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
// proposes what to drop: a single short run cannot see a loss of a few percent.
func (r *optimizeRun) notSlowerThan(ctx context.Context, original *Candidate, prunedPath string) bool {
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
		return true
	}
	agg := rep.Aggregate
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
	parentNode := r.arch.byID[best.ParentID]
	parentSrc := string(r.ctrlRaw)
	if parentNode != nil && parentNode.ID != "root" {
		if b, err := os.ReadFile(parentNode.SourcePath); err == nil {
			parentSrc = string(b)
		}
	}
	candBytes, err := os.ReadFile(best.SourcePath)
	if err != nil {
		return nil, false
	}
	candSrc := string(candBytes)
	pLines, cLines, hunks := computeDiffHunks(parentSrc, candSrc)
	if len(hunks) < 2 || len(hunks) > 8 {
		return nil, false
	}
	currentSrc := candSrc
	refGain, ok := r.dropoutT1Gain(ctx, "dropout-"+best.ID+"-ref", best.SourcePath, best.Family)
	if !ok {
		return nil, false
	}
	dropped := 0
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
		}
	}
	for idx := len(hunks) - 1; idx >= 0; idx-- {
		if ctx.Err() != nil {
			break
		}
		pLinesCur, cLinesCur, hunksCur := computeDiffHunks(parentSrc, currentSrc)
		if idx >= len(hunksCur) {
			continue
		}
		trialSrc := revertHunk(pLinesCur, cLinesCur, hunksCur[idx])
		if trialSrc == currentSrc {
			continue
		}
		if trialSrc == parentSrc {
			hunkAttrs[idx].MarginalGainPct = round3(refGain)
			continue
		}
		trialPath := filepath.Join(r.outDir, fmt.Sprintf("dropout-%s-h%d%s", best.ID, idx, r.ext))
		if werr := os.WriteFile(trialPath, []byte(trialSrc), 0o644); werr != nil {
			continue
		}
		t1Gain, ok := r.dropoutT1Gain(ctx, fmt.Sprintf("dropout-%s-h%d", best.ID, idx), trialPath, best.Family)
		if ok {
			hunkAttrs[idx].MarginalGainPct = round3(refGain - t1Gain)
			if t1Gain >= refGain-dropoutTolerancePct {
				currentSrc = trialSrc
				hunkAttrs[idx].Kept = false
				dropped++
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
