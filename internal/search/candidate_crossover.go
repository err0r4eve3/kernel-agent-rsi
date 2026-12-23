package search

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// tryCrossover merges a winner with the best winner of another family (A ⊕ B) at zero LLM cost.
// A non-nil error means the run must stop.
func (r *optimizeRun) tryCrossover(ctx context.Context, c *candidateEval) error {
	if !r.cfg.EnableCrossover || !c.rep.Passed || c.gainPct <= 0 {
		return nil
	}
	partner := r.pickCrossoverPartner(c)
	if partner == nil {
		return nil
	}
	partnerBytes, err := os.ReadFile(partner.SourcePath)
	if err != nil {
		return nil
	}
	merged, ok, _ := patch.RecombineDiffs(string(r.ctrlRaw), c.src, string(partnerBytes))
	if !ok {
		return nil
	}
	if !r.cfg.SkipT0 {
		if gErr := tools.CheckProtectedDiff(string(r.ctrlRaw), merged, r.cfg.ProtectedPatterns); gErr != "" {
			return nil // the merge is unusable, but the candidate itself is fine
		}
	}
	r.mu.Lock()
	seen := r.arch.Seen(merged)
	r.mu.Unlock()
	if seen {
		return nil
	}
	return r.evalCrossover(ctx, c, partner, merged)
}

func (r *optimizeRun) pickCrossoverPartner(c *candidateEval) *Candidate {
	r.mu.Lock()
	defer r.mu.Unlock()
	var bestPartner *Candidate
	for _, other := range r.arch.All {
		if other == nil || !other.Valid || other.ID == "root" || other.ID == c.id {
			continue
		}
		if other.Family == c.fam || other.SpeedupPct <= 0 {
			continue
		}
		key := pairKey(c.id, other.ID)
		if r.triedCrossovers[key] {
			continue
		}
		if bestPartner == nil || other.SpeedupPct > bestPartner.SpeedupPct {
			bestPartner = other
		}
	}
	if bestPartner != nil {
		r.triedCrossovers[pairKey(c.id, bestPartner.ID)] = true
	}
	return bestPartner
}

func (r *optimizeRun) evalCrossover(ctx context.Context, c *candidateEval, partner *Candidate, merged string) error {
	xID := crossoverID(c.id, partner.ID)
	xPath := unusedPath(filepath.Join(r.outDir, xID), r.ext)
	if err := os.WriteFile(xPath, []byte(merged), 0o644); err != nil {
		return nil
	}
	family := c.fam + "+" + partner.Family
	r.sum.Telemetry.CrossoverAttempts++
	r.sum.Telemetry.ZeroLLMEvals++
	start := time.Now()
	xcfg := r.screenConfig(xID, xPath, family)
	xcfg.Parent = r.episodeParent(c.id)
	if pp := r.episodeParent(partner.ID); pp != nil && (xcfg.Parent == nil || pp.GainPct > xcfg.Parent.GainPct) {
		xcfg.Parent = pp // a merge must beat the better one of its parents
	}
	xrep, err := r.screen(ctx, xcfg)
	r.totalEvalMs += time.Since(start).Milliseconds()
	if stopsRun(ctx, err) {
		return err
	}
	if err != nil {
		return nil
	}
	r.sum.Telemetry.CandidatesEvaluated++
	if xrep.ReusedFrom != "" {
		r.sum.Telemetry.ResultReuses++
	}
	xg, xv := screenVerdictGain(xrep, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
	xLats, xVerds, _ := extractCaseMetrics(xrep.Verdicts)
	bestParentGain := math.Max(c.gainPct, partner.SpeedupPct)
	deltaOverBest := screenParentDeltaPct(xrep, "parents", bestParentGain, xg)
	xValid := xrep.Passed && deltaOverBest > 0
	if xrep.Passed && deltaOverBest <= 0 {
		xv = "REGRESSION_VS_PARENT"
	}
	r.mu.Lock()
	r.arch.Record(Candidate{
		ID:              xID,
		ParentID:        c.id,
		Family:          family,
		EpisodeID:       xrep.EpisodeRecorded,
		SourcePath:      xPath,
		Verdict:         xv,
		SpeedupPct:      xg,
		ParentDeltaPct:  deltaOverBest,
		CaseLatenciesUs: xLats,
		CaseVerdicts:    xVerds,
		FeatureX:        c.featX,
		FeatureY:        int(xg / 5.0),
		Island:          c.snap.iter % maxInt(1, r.arch.NumIslands),
		Valid:           xValid,
	}, merged)
	r.feedback.push(feedbackResult, fmt.Sprintf("%s (crossover of %s and %s): %s %.2f%% (vs best parent %+.2f%%)", xID, c.id, partner.ID, xv, xg, deltaOverBest))
	if xValid {
		r.sum.Telemetry.CrossoverWins++
		r.bandit.Observe(family, deltaOverBest, true)
	} else {
		r.bandit.Observe(family, deltaOverBest, false)
	}
	r.saveSearchStateLocked()
	r.mu.Unlock()
	return nil
}

// crossoverID names a merge after both parents. A merge of merges grows with every generation, so a
// long name is cut and closed with a hash to stay a valid file name.
func crossoverID(a, b string) string {
	id := "x-" + a + "-" + b
	if len(id) > 100 {
		id = id[:80] + "-" + hashContent(id)[:12]
	}
	return id
}

func pairKey(a, b string) string {
	if a < b {
		return a + "|" + b
	}
	return b + "|" + a
}
