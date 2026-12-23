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

// runOptimizationDropout ablates each independent diff hunk between best and its parent.
// Any hunk whose removal stays correct and within 0.5% of best.SpeedupPct is dropped before confirmChampion.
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
	currentGain := best.SpeedupPct
	dropped := 0
	for idx := len(hunks) - 1; idx >= 0; idx-- {
		if ctx.Err() != nil {
			break
		}
		pLinesCur, cLinesCur, hunksCur := computeDiffHunks(parentSrc, currentSrc)
		if idx >= len(hunksCur) {
			continue
		}
		trialSrc := revertHunk(pLinesCur, cLinesCur, hunksCur[idx])
		if trialSrc == currentSrc || trialSrc == parentSrc {
			continue
		}
		trialPath := filepath.Join(r.outDir, fmt.Sprintf("dropout-%s-h%d%s", best.ID, idx, r.ext))
		if werr := os.WriteFile(trialPath, []byte(trialSrc), 0o644); werr != nil {
			continue
		}
		scfg := r.screenConfig(fmt.Sprintf("dropout-%s-h%d", best.ID, idx), trialPath, best.Family)
		scfg.T1Only = true
		scfg.MemoryStore = nil
		rep, serr := r.screen(ctx, scfg)
		if serr != nil || rep.ErrorStage != "" || len(rep.T1Summary) == 0 {
			continue
		}
		t1Gain := funnel.WeightedT1GainPctWithMode(rep.T1Summary, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
		if t1Gain >= currentGain-0.5 {
			currentSrc = trialSrc
			if t1Gain > currentGain {
				currentGain = t1Gain
			}
			dropped++
		}
	}
	if dropped == 0 {
		_ = pLines
		_ = cLines
		return nil, false
	}
	outPath := filepath.Join(r.outDir, fmt.Sprintf("%s-dropout%s", best.ID, r.ext))
	if err := os.WriteFile(outPath, []byte(currentSrc), 0o644); err != nil {
		return nil, false
	}
	pruned := *best
	pruned.ID = best.ID + dropoutSuffix
	pruned.SourcePath = outPath
	pruned.SourceHash = hashContent(currentSrc)
	pruned.Confirmed = nil
	r.mu.Lock()
	r.arch.Record(pruned, currentSrc)
	stored := r.arch.byID[pruned.ID]
	r.mu.Unlock()
	return stored, stored != nil
}
