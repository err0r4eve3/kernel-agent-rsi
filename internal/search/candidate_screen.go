package search

import (
	"context"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// tuneCandidate runs the proposal's own parameter sweep at zero LLM cost and switches the
// candidate to its winner. A non-nil report means the winner already passed T2.
func (r *optimizeRun) tuneCandidate(ctx context.Context, c *candidateEval) (*funnel.ScreenReport, attemptResult) {
	if c.prop.TuneSpace == nil || len(c.prop.TuneSpace.Params) == 0 {
		return nil, attemptProceed
	}
	if why := r.checkTuneParams(*c.prop.TuneSpace); why != "" {
		return nil, r.noSweepWinner(c, why)
	}
	start := time.Now()
	tc := r.tuneConfig(ctx, c.path, *c.prop.TuneSpace, "tune-"+c.id)
	tc.EpisodeParent = r.episodeParent(c.snap.parentID)
	tr, err := RunAutotune(tc)
	r.totalEvalMs += time.Since(start).Milliseconds()
	if stopsRun(ctx, err) {
		c.outcome.err = err
		return nil, attemptDone
	}
	if err != nil {
		return nil, r.noSweepWinner(c, "sweep error: "+err.Error())
	}
	if r.sum.TuneReport == nil || tr.BestGain > r.sum.TuneReport.BestGain {
		trCopy := tr
		r.sum.TuneReport = &trCopy
	}
	r.countSweep(tr)
	r.sum.Telemetry.AutotuneTrials += tr.TrialsRun
	r.sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
	r.sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
	if tr.BestCandPath == "" {
		return nil, r.noSweepWinner(c, fmt.Sprintf("none of %d trials beat the control", tr.TrialsRun))
	}
	bb, err := os.ReadFile(tr.BestCandPath)
	if err != nil {
		return nil, r.noSweepWinner(c, "sweep winner is unreadable: "+err.Error())
	}
	if why := r.checkSweepWinner(c, string(bb)); why != "" {
		return nil, r.noSweepWinner(c, why)
	}
	c.path, c.src = tr.BestCandPath, string(bb)
	// Eliminate duplicate T2 run when autotune already verified the winner at T2.
	if tr.T2Verified > 0 && len(tr.BestVerdicts) > 0 {
		return &funnel.ScreenReport{
			StageReached:    "T2",
			Passed:          tr.BestGain > 0,
			Verdicts:        tr.BestVerdicts,
			EpisodeRecorded: tr.BestEpisodeID,
			Aggregate:       tr.BestAggregate,
		}, attemptProceed
	}
	return nil, attemptProceed
}

// checkTuneParams rejects sweeps over protected settings; it returns the reason or "".
func (r *optimizeRun) checkTuneParams(space TuneSpace) string {
	if r.cfg.SkipT0 {
		return ""
	}
	names := make(map[string]string, len(space.Params))
	for k := range space.Params {
		names[k] = ""
	}
	return tools.CheckProtectedParamOverrides(names, r.cfg.ProtectedPatterns)
}

// checkSweepWinner applies the edit rules to the tuned source, which the gates before the sweep did
// not see, and registers it as evaluated. It returns the reason for a rejection or "".
func (r *optimizeRun) checkSweepWinner(c *candidateEval, src string) string {
	if src == c.src && !c.sweepOnly {
		return "" // the proposed values won; this source passed every gate already
	}
	if r.sameCode(src, c.snap.parentSource) {
		return "the parent's current values are still the best"
	}
	if !r.cfg.SkipT0 {
		if why := tools.CheckProtectedDiff(c.snap.parentSource, src, r.cfg.ProtectedPatterns); why != "" {
			return "patch guard rejected the sweep winner: " + why
		}
	}
	if lvs := patch.ValidateLockedRegions(c.snap.parentSource, src, patch.LockPolicy{LockSignatures: r.cfg.LockKernelSignatures}); len(lvs) > 0 {
		return "the sweep winner changes a locked region: " + lvs[0].Message
	}
	canon := CanonicalCodeHash(src)
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.arch.Seen(src) || (!r.cfg.SkipT0 && r.seenCanonical[canon]) {
		return "the sweep winner was already evaluated"
	}
	r.seenCanonical[canon] = true
	return ""
}

// noSweepWinner reports a sweep without a usable winner. A pure sweep ends there: its template is the
// parent, not a new candidate. A structural edit goes on with the values it was proposed with.
func (r *optimizeRun) noSweepWinner(c *candidateEval, why string) attemptResult {
	r.recordFailureDigest(c.id + " (" + c.fam + "): parameter sweep: " + why)
	if !c.sweepOnly {
		return attemptProceed
	}
	c.outcome.summary = c.id + " (" + c.fam + "): sweep without a winner: " + why
	r.mu.Lock()
	r.lastOutcomeLine = c.outcome.summary
	r.bandit.Observe(c.fam, 0, false)
	r.saveSearchStateLocked()
	r.mu.Unlock()
	return attemptDone
}

// screenCandidate runs the evaluation funnel in the candidate's GPU slot.
func (r *optimizeRun) screenCandidate(ctx context.Context, c *candidateEval) attemptResult {
	screenCfg := r.screenConfig(c.id, c.path, c.fam)
	screenCfg.Parent = r.episodeParent(c.snap.parentID)
	// Only disable T1 early stopping when the proposal explicitly targets a strict subset of cases.
	isSubset := len(c.prop.TargetCases) > 0 && len(c.prop.TargetCases) < len(r.cfg.Cases)
	if !r.cfg.DisableEarlyStop && !(r.cfg.EnableAutoRouter && len(r.cfg.Cases) > 1) && !isSubset {
		lv := 0.5
		screenCfg.EarlyStopLambda = &lv
	}
	if c.stagingTTL > 0 {
		screenCfg.T1PruneMaxRegressionPct = 0
	}
	// The retry covers the preflight probes too: a busy host is as temporary as a GPU fault.
	err := retryInfra(ctx, func() error {
		_, err := r.sched.Submit(ctx, scheduler.WorkItem{
			ID:         c.id,
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceGPU,
			Slot:       fmt.Sprintf("slot-%d", r.defaultDev),
			Preflight:  r.preflightIDs,
			Execute: func(sctx context.Context) error {
				screenCfg.Ctx = sctx
				var ferr error
				c.rep, ferr = funnel.RunScreen(screenCfg)
				return ferr
			},
		})
		if err != nil && strings.Contains(err.Error(), "preflight probe") {
			err = hostGuardFault(err)
		}
		return err
	})
	r.totalEvalMs += time.Since(c.evalStart).Milliseconds()
	if stopsRun(ctx, err) {
		c.outcome.err = err
		return attemptDone
	}
	if err != nil {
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
	case "check", "corner_check", "post_bench_replay":
		return "INCORRECT"
	case "oracle":
		return "INCORRECT_ORACLE"
	case "identical_binary":
		return "UNCHANGED_BINARY"
	case "isa_noop":
		return "UNCHANGED_ISA"
	case "resource_cliff":
		return "RESOURCE_CLIFF"
	default:
		return "REJECTED_" + rep.StageReached
	}
}

// computeParentDeltaPct returns the candidate's relative latency reduction % vs its parent.
// Both parentSpeedupPct and candGainPct are measured relative to root (higher = faster).
// Positive iff the candidate is faster than its parent.
func computeParentDeltaPct(parentID string, parentSpeedupPct, candGainPct float64) float64 {
	if parentID == "" || parentID == "root" {
		return candGainPct
	}
	return memory.StepGainPct(parentSpeedupPct, candGainPct)
}

// episodeParent describes the parent for the memory episode of its child. Only an accepted parent other
// than the root contributes its episode and gain.
func (r *optimizeRun) episodeParent(id string) *funnel.EpisodeParent {
	r.mu.Lock()
	defer r.mu.Unlock()
	p := r.arch.byID[id]
	if p == nil {
		return nil
	}
	out := &funnel.EpisodeParent{SHA256: p.SourceHash}
	if p.ID != "root" && p.Valid && p.SpeedupPct > 0 {
		out.EpisodeID, out.GainPct = p.EpisodeID, p.SpeedupPct
	}
	return out
}

// trustedTiming reports whether the screen measured the candidate and the measurement counts. A compile
// error, an early stop, a wrong result, or an invalid protocol says nothing about speed.
func trustedTiming(rep funnel.ScreenReport) bool {
	for _, v := range rep.Verdicts {
		if v.Verdict == "INCORRECT" || v.Verdict == "CHECK_MEASUREMENT" {
			return false
		}
	}
	return len(rep.Verdicts) > 0
}

// screenParentDeltaPct is computeParentDeltaPct for a finished screen, and 0 without a trusted timing.
// The untimed gain of 0% would otherwise look like a collapse against every fast parent.
func screenParentDeltaPct(rep funnel.ScreenReport, parentID string, parentSpeedupPct, candGainPct float64) float64 {
	if !trustedTiming(rep) {
		return 0
	}
	return computeParentDeltaPct(parentID, parentSpeedupPct, candGainPct)
}

// recheckDirectParentABBA runs a direct interleaved paired T2 screen with the parent source as ControlPath
// so thermal or clock drift between historical parent scoring and current candidate scoring never prunes a real improvement.
func (r *optimizeRun) recheckDirectParentABBA(ctx context.Context, c *candidateEval, parentPath string) (float64, bool) {
	if c.rep.ReusedFrom != "" || c.rep.ErrorStage == "identical_binary" || r.sameCode(c.src, c.snap.parentSource) {
		return 0, false
	}
	if _, err := os.Stat(parentPath); err != nil {
		return 0, false
	}
	h2hCfg := r.screenConfig(c.id+"-h2h-"+c.snap.parentID, c.path, c.fam)
	h2hCfg.ControlPath = parentPath
	h2hCfg.Parent = nil
	h2hCfg.MemoryStore = nil
	h2hCfg.CacheFile = ""
	h2hCfg.RecordFile = ""
	h2hCfg.ResultCacheFile = ""
	h2hCfg.SkipT0 = true
	h2hCfg.EarlyStopLambda = nil
	h2hCfg.T1PruneMaxRegressionPct = 0
	if h2hCfg.PairedProcs > 3 {
		h2hCfg.PairedProcs = 3
	}
	var directRep funnel.ScreenReport
	err := retryInfra(ctx, func() error {
		_, err := r.sched.Submit(ctx, scheduler.WorkItem{
			ID:         c.id + "-h2h",
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceGPU,
			Slot:       fmt.Sprintf("slot-%d", r.defaultDev),
			Preflight:  r.preflightIDs,
			Execute: func(sctx context.Context) error {
				h2hCfg.Ctx = sctx
				var ferr error
				directRep, ferr = funnel.RunScreen(h2hCfg)
				return ferr
			},
		})
		if err != nil && strings.Contains(err.Error(), "preflight probe") {
			err = hostGuardFault(err)
		}
		return err
	})
	if err != nil || !directRep.Passed || !trustedTiming(directRep) {
		return 0, false
	}
	directGain, _ := screenVerdictGain(directRep, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
	return directGain, true
}

// scoreCandidate turns the funnel report into a verdict and the feedback for the next turn.
func (r *optimizeRun) scoreCandidate(ctx context.Context, c *candidateEval) {
	c.wallSec = time.Since(c.evalStart).Seconds()

	c.gainPct, c.verdict = screenVerdictGain(c.rep, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
	c.caseLats, c.caseVerds, c.caseBases = extractCaseMetrics(c.rep.Verdicts)
	if len(c.rep.Verdicts) == 0 {
		c.verdict = verdictForStage(c.rep)
	}
	r.mu.Lock()
	var parentSpeedupPct float64
	var parentSourcePath string
	if p := r.arch.byID[c.snap.parentID]; p != nil {
		parentSpeedupPct = p.SpeedupPct
		parentSourcePath = p.SourcePath
	}
	r.mu.Unlock()
	c.parentSpeedupPct = parentSpeedupPct
	c.parentDeltaPct = screenParentDeltaPct(c.rep, c.snap.parentID, parentSpeedupPct, c.gainPct)
	c.improvedParent = c.rep.Passed && (c.snap.parentID == "" || c.snap.parentID == "root" || parentSpeedupPct <= 0 || c.parentDeltaPct > 0)
	// Guard against cross-turn GPU clock/thermal drift when comparing against a cached parent score:
	// if the candidate beat root (gainPct > 0) and passed correctness, yet static cached comparison
	// looks <= 0% vs parent, run a direct same-allocation paired ABBA (parent as control vs candidate).
	if c.rep.Passed && !c.improvedParent && c.gainPct > 0 && c.snap.parentID != "" && c.snap.parentID != "root" && parentSourcePath != "" {
		if directDelta, ok := r.recheckDirectParentABBA(ctx, c, parentSourcePath); ok && directDelta > 0 {
			c.parentDeltaPct = directDelta
			c.gainPct = 100.0 - (100.0-parentSpeedupPct)*(100.0-directDelta)/100.0
			c.improvedParent = true
			c.verdict = "GAIN"
		}
	}
	if c.rep.Passed && !c.improvedParent {
		c.verdict = "REGRESSION_VS_PARENT"
	}
	if c.attempt == 0 {
		r.mu.Lock()
		r.firstTryAttempts++
		if c.improvedParent {
			r.firstTryValid++
		}
		r.mu.Unlock()
	}
	if c.rep.ErrorStage == "identical_binary" {
		r.mu.Lock()
		r.sum.Telemetry.IdenticalBinarySkips++
		r.mu.Unlock()
		r.recordFailureDigest(c.id + ": " + c.rep.Reason)
	}
	if c.rep.ReusedFrom != "" {
		r.sum.Telemetry.ResultReuses++
		r.recordFailureDigest(c.id + ": " + c.rep.Reason + "; change the generated code")
	}
	r.publishEvidence(ctx, c)
	if c.improvedParent {
		c.outcome.hadValid = true
		if c.gainPct > c.outcome.bestGainPct {
			c.outcome.bestGainPct = c.gainPct
		}
	}
	if !trustedTiming(c.rep) {
		c.outcome.summary = fmt.Sprintf("%s (%s): %s", c.id, c.fam, c.verdict)
	} else if c.snap.parentID != "" && c.snap.parentID != "root" {
		c.outcome.summary = fmt.Sprintf("%s (%s): %s %.2f%% (vs parent %+.2f%%)", c.id, c.fam, c.verdict, c.gainPct, c.parentDeltaPct)
	} else {
		c.outcome.summary = fmt.Sprintf("%s (%s): %s %.2f%%", c.id, c.fam, c.verdict, c.gainPct)
	}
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
	if c.verdict == "REGRESSION" || c.verdict == "REGRESSION_VS_PARENT" || c.verdict == "INCORRECT" || c.verdict == "COMPILE_ERROR" {
		r.lastGuardrailLine = fmt.Sprintf("avoid %s (%s)", c.fam, c.verdict)
	}
	r.mu.Unlock()
}

// publishEvidence sends per-case outcomes, diagnostics, and an optional profile to the next turn.
func (r *optimizeRun) publishEvidence(ctx context.Context, c *candidateEval) {
	evidence := ""
	if len(c.rep.Verdicts) > 0 {
		evidence = r.describeVerdicts(ctx, c)
	} else if c.rep.ErrorStage == "" && (c.rep.T0Lint == nil || c.rep.T0Lint.Passed) {
		evidence = fmt.Sprintf("%s (%s): %s", c.id, c.verdict, c.rep.Reason)
	}
	if evidence != "" {
		if !c.improvedParent {
			pid := c.snap.parentID
			if pid == "" {
				pid = "root"
			}
			if c.rep.Passed && c.snap.parentID != "" && c.snap.parentID != "root" && c.parentSpeedupPct > 0 {
				evidence = fmt.Sprintf("[NOT ACCEPTED — slower than parent %s (root %.1f%% vs parent %.1f%%, %+.1f%% vs parent); parent remains %s] %s",
					pid, c.gainPct, c.parentSpeedupPct, c.parentDeltaPct, pid, evidence)
			} else {
				evidence = fmt.Sprintf("[NOT ACCEPTED — parent remains %s] %s", pid, evidence)
			}
		}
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
		if c.rep.ResourceDiff != nil {
			bn := c.fam + " " + r.cfg.ProfileSummary
			if tr := CheckBottleneckAlignment(c.snap.parentSource, c.src, bn, c.rep.ResourceDiff); tr.Trivial {
				r.mu.Lock()
				r.sum.Telemetry.TrivialNoopRejects++
				r.lastGuardrailLine = tr.Reason + ": " + tr.Detail
				r.mu.Unlock()
				evidence += "\nbottleneck_alignment: " + tr.Detail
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
	if (len(r.cfg.ProfileCmd) > 0 || r.cfg.T1Resident != nil || r.cfg.ProfilerBackend != "") && c.rep.ErrorStage == "" && len(r.cfg.Cases) > 0 && ((c.rep.Passed && c.gainPct > 0) || r.sum.Telemetry.ProfileRuns <= 1) {
		shouldProfile := true
		if !c.submitted && r.cfg.EnableProfileClustering && r.sum.Telemetry.ProfileRuns > 1 {
			r.mu.Lock()
			shouldProfile = shouldProfileCandidateByCluster(r.arch, c.id, c.gainPct, c.rep.CompilerDiag, 3)
			r.mu.Unlock()
		}
		if shouldProfile {
			profCases := selectProfileCases(r.cfg.Cases, c.caseLats)
			backend, prof, reason := r.runProfile(ctx, c.path, profCases, "")
			kept := "not available: " + reason
			if prof != "" {
				kept = "[" + backend + "] " + prof
				line += "\nprofile: " + prof
				r.mu.Lock()
				r.sum.Telemetry.ProfileRuns++
				r.mu.Unlock()
			}
			r.mu.Lock()
			r.lastProfile = kept
			r.mu.Unlock()
		}
	}
	r.mu.Lock()
	r.lastCandidateEvidence = line
	r.mu.Unlock()
	return line
}
