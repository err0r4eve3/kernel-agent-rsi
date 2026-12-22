package search

import (
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// tryCrossover merges a winner with the best winner of another family (A ⊕ B) at zero LLM cost.
func (r *optimizeRun) tryCrossover(c *candidateEval) attemptResult {
	if !r.cfg.EnableCrossover || !c.rep.Passed || c.gainPct <= 0 {
		return attemptProceed
	}
	partner := r.pickCrossoverPartner(c)
	if partner == nil {
		return attemptProceed
	}
	partnerBytes, err := os.ReadFile(partner.SourcePath)
	if err != nil {
		return attemptProceed
	}
	merged, ok, _ := patch.RecombineDiffs(string(r.ctrlRaw), c.src, string(partnerBytes))
	if !ok {
		return attemptProceed
	}
	if !r.cfg.SkipT0 {
		if gErr := tools.CheckProtectedDiff(string(r.ctrlRaw), merged, r.cfg.ProtectedPatterns); gErr != "" {
			return attemptRepair
		}
	}
	r.mu.Lock()
	seen := r.arch.Seen(merged)
	r.mu.Unlock()
	if !seen {
		r.evalCrossover(c, partner, merged)
	}
	return attemptProceed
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

func (r *optimizeRun) evalCrossover(c *candidateEval, partner *Candidate, merged string) {
	xID := fmt.Sprintf("x-%s-%s", c.id, partner.ID)
	xPath := filepath.Join(r.outDir, xID+r.ext)
	if err := os.WriteFile(xPath, []byte(merged), 0o644); err != nil {
		return
	}
	family := c.fam + "+" + partner.Family
	r.sum.Telemetry.CrossoverAttempts++
	r.sum.Telemetry.ZeroLLMEvals++
	start := time.Now()
	screenCfg := r.screenConfig(xID, xPath, family)
	screenCfg.AdaptiveT2 = true
	xrep, err := funnel.RunScreen(screenCfg)
	r.totalEvalMs += time.Since(start).Milliseconds()
	if err != nil {
		return
	}
	r.sum.Telemetry.CandidatesEvaluated++
	xg, xv := weightedVerdictGain(xrep.Verdicts, r.cfg.CaseWeights)
	xLats, xVerds, _ := extractCaseMetrics(xrep.Verdicts)
	r.mu.Lock()
	r.arch.Record(Candidate{
		ID:              xID,
		ParentID:        c.id,
		Family:          family,
		EpisodeID:       xrep.EpisodeRecorded,
		SourcePath:      xPath,
		Verdict:         xv,
		SpeedupPct:      xg,
		CaseLatenciesUs: xLats,
		CaseVerdicts:    xVerds,
		FeatureX:        c.featX,
		FeatureY:        int(xg / 5.0),
		Island:          c.snap.iter % maxInt(1, r.arch.NumIslands),
		Valid:           xrep.Passed,
	}, merged)
	r.feedback.push(feedbackResult, fmt.Sprintf("%s (crossover of %s and %s): %s %.2f%%", xID, c.id, partner.ID, xv, xg))
	if xrep.Passed && xg > c.gainPct && xg > partner.SpeedupPct {
		r.sum.Telemetry.CrossoverWins++
		r.bandit.Observe(family, xg, true)
	}
	r.saveSearchStateLocked()
	r.mu.Unlock()
}

func pairKey(a, b string) string {
	if a < b {
		return a + "|" + b
	}
	return b + "|" + a
}
