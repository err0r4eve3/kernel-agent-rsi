package search

import (
	"context"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

// tuneCandidate runs the proposal's own parameter sweep at zero LLM cost and switches the
// candidate to its winner. A non-nil report means the winner already passed T2.
func (r *optimizeRun) tuneCandidate(c *candidateEval) *funnel.ScreenReport {
	if c.prop.TuneSpace == nil || len(c.prop.TuneSpace.Params) == 0 {
		return nil
	}
	start := time.Now()
	tr, err := RunAutotune(r.tuneConfig(c.path, *c.prop.TuneSpace, "tune-"+c.id))
	r.totalEvalMs += time.Since(start).Milliseconds()
	if err != nil {
		return nil
	}
	if r.sum.TuneReport == nil || tr.BestGain > r.sum.TuneReport.BestGain {
		trCopy := tr
		r.sum.TuneReport = &trCopy
	}
	r.sum.Telemetry.AutotuneTrials += tr.TrialsRun
	r.sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
	r.sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
	if tr.BestCandPath != "" {
		c.path = tr.BestCandPath
		if bb, rerr := os.ReadFile(c.path); rerr == nil {
			c.src = string(bb)
		}
	}
	// Eliminate duplicate T2 run when autotune already verified the winner at T2.
	if tr.T2Verified > 0 && len(tr.BestVerdicts) > 0 {
		return &funnel.ScreenReport{
			StageReached:    "T2",
			Passed:          tr.BestGain > 0,
			Verdicts:        tr.BestVerdicts,
			EpisodeRecorded: tr.BestEpisodeID,
		}
	}
	return nil
}

// screenCandidate runs the evaluation funnel in the candidate's GPU slot.
func (r *optimizeRun) screenCandidate(ctx context.Context, c *candidateEval) attemptResult {
	screenCfg := r.screenConfig(c.id, c.path, c.fam)
	// Only disable T1 early stopping when the proposal explicitly targets a strict subset of cases.
	isSubset := len(c.prop.TargetCases) > 0 && len(c.prop.TargetCases) < len(r.cfg.Cases)
	if !r.cfg.DisableEarlyStop && !(r.cfg.EnableAutoRouter && len(r.cfg.Cases) > 1) && !isSubset {
		lv := 0.5
		screenCfg.EarlyStopLambda = &lv
	}
	if c.stagingTTL > 0 {
		screenCfg.T1PruneMaxRegressionPct = 0
	}
	screenCfg.AdaptiveT2 = r.cfg.AdaptiveT2 || (r.cfg.EnableLongHorizon && c.snap.parentID != "root")
	_, err := r.sched.Submit(ctx, scheduler.WorkItem{
		ID:         c.id,
		CampaignID: r.campaignID,
		Kind:       scheduler.ResourceGPU,
		Slot:       fmt.Sprintf("slot-%d", r.defaultDev),
		Preflight:  r.preflightIDs,
		Execute: func(_ context.Context) error {
			var ferr error
			c.rep, ferr = funnel.RunScreen(screenCfg)
			return ferr
		},
	})
	r.totalEvalMs += time.Since(c.evalStart).Milliseconds()
	if err != nil {
		if len(r.preflightIDs) > 0 && strings.Contains(err.Error(), "preflight probe") {
			c.outcome.err = fmt.Errorf("host guard blocked GPU eval: %w", err)
			return attemptDone
		}
		c.brokenSrc = c.src
		var eLines []int
		c.diagTrace, eLines = r.compressDiag(err.Error())
		c.errorLines = eLines
		r.recordFailureDigest(c.diagTrace)
		return attemptRepair
	}
	r.sum.Telemetry.CandidatesEvaluated++
	r.mu.Lock()
	r.sum.Telemetry.T1PrunedT2Skips += c.rep.PromotionStats.T1RegressionPruned
	r.sum.Telemetry.T2ProcsSaved += c.rep.PromotionStats.T2ProcsSaved
	if len(c.rep.RooflineReports) > 0 {
		for _, rf := range c.rep.RooflineReports {
			if rf.RooflinePct > r.sum.Telemetry.BestRooflinePct {
				r.sum.Telemetry.BestRooflinePct = rf.RooflinePct
			}
		}
	}
	r.mu.Unlock()
	return attemptProceed
}

func verdictForStage(rep funnel.ScreenReport) string {
	switch rep.ErrorStage {
	case "compile":
		return "COMPILE_ERROR"
	case "sanitizer":
		return "SANITIZER_ERROR"
	case "check":
		return "INCORRECT"
	case "oracle":
		return "INCORRECT_ORACLE"
	case "identical_binary":
		return "UNCHANGED_BINARY"
	default:
		return "REJECTED_" + rep.StageReached
	}
}

// scoreCandidate turns the funnel report into a verdict and the feedback for the next turn.
func (r *optimizeRun) scoreCandidate(ctx context.Context, c *candidateEval) {
	if c.attempt == 0 {
		r.mu.Lock()
		r.firstTryAttempts++
		if c.rep.Passed {
			r.firstTryValid++
		}
		r.mu.Unlock()
	}
	c.wallSec = time.Since(c.evalStart).Seconds()

	c.gainPct, c.verdict = weightedVerdictGain(c.rep.Verdicts, r.cfg.CaseWeights)
	c.caseLats, c.caseVerds, c.caseBases = extractCaseMetrics(c.rep.Verdicts)
	if len(c.rep.Verdicts) == 0 {
		c.verdict = verdictForStage(c.rep)
	}
	if c.rep.ErrorStage == "identical_binary" {
		r.mu.Lock()
		r.sum.Telemetry.IdenticalBinarySkips++
		r.mu.Unlock()
		r.recordFailureDigest(c.id + ": " + c.rep.Reason)
	}
	r.publishEvidence(ctx, c)
	valid := c.rep.Passed
	if valid {
		c.outcome.hadValid = true
		if c.gainPct > c.outcome.bestGainPct {
			c.outcome.bestGainPct = c.gainPct
		}
	}
	c.outcome.summary = fmt.Sprintf("%s (%s): %s %.2f%%", c.id, c.fam, c.verdict, c.gainPct)
	r.mu.Lock()
	r.lastOutcomeLine = c.outcome.summary
	if len(c.caseLats) > 0 {
		var parts []string
		for _, cid := range r.cfg.Cases {
			if v, ok := c.caseLats[cid]; ok {
				parts = append(parts, fmt.Sprintf("%d:%.0f", cid, v))
			}
		}
		if len(parts) > 0 {
			r.lastOutcomeLine += " [" + strings.Join(parts, " ") + "us]"
		}
	}
	if c.verdict == "REGRESSION" || c.verdict == "INCORRECT" || c.verdict == "COMPILE_ERROR" {
		r.lastGuardrailLine = fmt.Sprintf("avoid %s (%s)", c.fam, c.verdict)
	}
	r.mu.Unlock()
}

// publishEvidence sends per-case outcomes, diagnostics, and an optional profile to the next turn.
func (r *optimizeRun) publishEvidence(ctx context.Context, c *candidateEval) {
	evidence := ""
	if len(c.rep.Verdicts) > 0 {
		evidence = r.describeVerdicts(ctx, c)
	} else if c.rep.ErrorStage == "" {
		evidence = fmt.Sprintf("%s (%s): %s", c.id, c.verdict, c.rep.Reason)
	}
	if evidence != "" {
		// Diagnostics first: a long profile must not push them past the size cap.
		var diags []string
		if c.rep.ResourceDiff != nil && c.rep.ResourceDiff.Summary != "" {
			diags = append(diags, "resources: "+trimMax(c.rep.ResourceDiff.Summary, 200))
		}
		if c.rep.NumericalDiag != nil && c.rep.NumericalDiag.Summary != "" {
			diags = append(diags, "numerical: "+trimMax(c.rep.NumericalDiag.Category+": "+c.rep.NumericalDiag.Summary, 200))
		}
		if len(diags) > 0 {
			head, prof, hasProf := strings.Cut(evidence, "\nprofile: ")
			evidence = head + "; " + strings.Join(diags, "; ")
			if hasProf {
				evidence += "\nprofile: " + prof
			}
		}
		r.mu.Lock()
		r.feedback.push(feedbackResult, evidence)
		r.mu.Unlock()
	}
}

func (r *optimizeRun) describeVerdicts(ctx context.Context, c *candidateEval) string {
	line := fmt.Sprintf("%s (%s): total %+.2f%%", c.id, c.verdict, -c.gainPct)
	for _, v := range c.rep.Verdicts {
		if v.MeanReductionPct != nil {
			line += fmt.Sprintf("; case %v %s %+.1f%%", v.Case, v.Verdict, -*v.MeanReductionPct)
		} else {
			line += fmt.Sprintf("; case %v %s", v.Case, v.Verdict)
		}
	}
	line += " (latency change, negative = faster)"
	if len(r.cfg.ProfileCmd) > 0 && c.rep.ErrorStage == "" && len(r.cfg.Cases) > 0 && ((c.rep.Passed && c.gainPct > 0) || r.sum.Telemetry.ProfileRuns <= 1) {
		shouldProfile := true
		if r.cfg.EnableProfileClustering && r.sum.Telemetry.ProfileRuns > 1 {
			r.mu.Lock()
			shouldProfile = shouldProfileCandidateByCluster(r.arch, c.id, c.gainPct, c.rep.CompilerDiag, 3)
			r.mu.Unlock()
		}
		if shouldProfile {
			if prof := runProfileCmd(ctx, r.cfg.ProfileCmd, c.path, r.cfg.Cases[0], r.sourceCacheDir(c.path)); prof != "" {
				line += "\nprofile: " + prof
				r.mu.Lock()
				r.sum.Telemetry.ProfileRuns++
				r.mu.Unlock()
			}
		}
	}
	r.mu.Lock()
	r.lastCandidateEvidence = line
	r.mu.Unlock()
	return line
}
