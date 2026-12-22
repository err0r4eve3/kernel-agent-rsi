package search

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// runDay0Tune sweeps the control's own knobs before the first LLM turn, at zero LLM cost.
func (r *optimizeRun) runDay0Tune(ctx context.Context) {
	if r.cfg.AutoDay0Tune == nil || !*r.cfg.AutoDay0Tune || r.cfg.Adapter == nil || r.cfg.Verifier == nil || len(r.cfg.Cases) == 0 {
		return
	}
	params := make(map[string][]string)
	for _, k := range patch.DiscoverKnobs(string(r.ctrlRaw)) {
		if len(k.Values) > 1 {
			params[k.Name] = k.Values
		}
	}
	if len(params) == 0 {
		return
	}
	trials := r.cfg.Day0MaxTrials
	if trials <= 0 {
		trials = 12
	}
	start := time.Now()
	tr, err := RunAutotune(r.tuneConfig(r.cfg.ControlPath, TuneSpace{Params: params, Strategy: "surrogate", MaxTrials: trials}, "day0-tune"))
	r.totalEvalMs += time.Since(start).Milliseconds()
	if err != nil || tr.TrialsRun == 0 {
		return
	}
	trCopy := tr
	r.sum.TuneReport = &trCopy
	r.sum.Telemetry.Day0TuneTrials = tr.TrialsRun
	r.sum.Telemetry.AutotuneTrials += tr.TrialsRun
	r.sum.Telemetry.ZeroLLMSteps++
	r.sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
	r.sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
	if tr.BestCandPath != "" && tr.BestGain > 0 {
		r.recordDay0Winner(ctx, tr)
	}
}

func (r *optimizeRun) recordDay0Winner(ctx context.Context, tr TuneReport) {
	bb, err := os.ReadFile(tr.BestCandPath)
	if err != nil {
		return
	}
	bestSrc := string(bb)
	r.seenCanonical[CanonicalCodeHash(bestSrc)] = true
	for cid, bu := range tr.BestCaseBaselineUs {
		if _, exists := r.baselineUs[cid]; !exists && bu > 0 {
			r.baselineUs[cid] = bu
		}
	}
	rec := Candidate{
		ID:              "day0-best",
		ParentID:        "root",
		Family:          "day0-autotune",
		EpisodeID:       tr.BestEpisodeID,
		SourcePath:      tr.BestCandPath,
		Verdict:         "GAIN",
		SpeedupPct:      tr.BestGain,
		CaseLatenciesUs: tr.BestCaseLatenciesUs,
		CaseVerdicts:    tr.BestCaseVerdicts,
		Island:          0,
		Valid:           true,
	}
	r.arch.Record(rec, bestSrc)
	r.lastOutcomeLine = fmt.Sprintf("day0-best (day0-autotune): GAIN %.2f%%", tr.BestGain)
	r.feedback.push(feedbackResult, r.lastOutcomeLine)
	if r.lh != nil {
		r.lh.Observe(ctx, rec, string(r.ctrlRaw), bestSrc, "", nil, &r.sum)
	}
}
