package search

import (
	"context"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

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

// screenCandidate runs the evaluation funnel in the candidate's GPU slot.
func (r *optimizeRun) screenCandidate(ctx context.Context, c *candidateEval) attemptResult {
	screenCfg := r.screenConfig(ctx, c.id, c.path, c.fam)
	screenCfg.CampaignID = r.campaignID
	screenCfg.Task = nonEmpty(r.cfg.taskName, verify.CanonicalTaskName(r.cfg.ControlPath))
	screenCfg.Hypothesis = c.prop.Hypothesis
	screenCfg.Confirmed = r.campaignID == ""
	screenCfg.Parent = r.episodeParent(c.snap.parentID)
	// Only disable T1 early stopping when the proposal explicitly targets a strict subset of cases.
	isSubset := len(c.prop.TargetCases) > 0 && len(c.prop.TargetCases) < len(r.cfg.Cases)
	if !r.cfg.DisableEarlyStop && !(r.cfg.EnableAutoRouter && len(r.cfg.Cases) > 1) && !isSubset {
		lv := 0.5
		screenCfg.EarlyStopLambda = &lv
	}
	if r.cfg.DisableEarlyStop || c.stagingTTL > 0 {
		screenCfg.T1PruneMaxRegressionPct = 0
	}
	var err error
	c.rep, err = r.screen(ctx, screenCfg)
	if stopsRun(ctx, err) {
		c.outcome.err = err
		return attemptDone
	}
	if err != nil {
		c.brokenSrc = c.src
		c.diagTrace = r.compressDiag(err.Error())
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
	h2hCfg := r.screenConfig(ctx, c.id+"-h2h-"+c.snap.parentID, c.path, c.fam)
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
	directRep, err := r.screen(ctx, h2hCfg)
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
	switch verify.CanonicalVerdict(c.verdict, "") {
	case "REGRESSION", "REGRESSION_VS_PARENT", "INCORRECT", "COMPILE_ERROR":
		r.lastGuardrailLine = fmt.Sprintf("avoid %s (%s)", c.fam, c.verdict)
		r.sum.LastGuardrail = r.lastGuardrailLine
	}
	r.mu.Unlock()
}

// publishEvidence captures per-case verdicts, optional profiling, and bottleneck-alignment telemetry.
func (r *optimizeRun) publishEvidence(ctx context.Context, c *candidateEval) {
	if len(c.rep.Verdicts) > 0 {
		r.describeVerdicts(ctx, c)
	}
	if c.rep.ResourceDiff != nil {
		bn := c.fam + " " + r.cfg.ProfileSummary
		if tr := CheckBottleneckAlignment(c.snap.parentSource, c.src, bn, c.rep.ResourceDiff); tr.Trivial {
			r.mu.Lock()
			r.sum.Telemetry.TrivialNoopRejects++
			r.lastGuardrailLine = tr.Reason + ": " + tr.Detail
			r.sum.LastGuardrail = r.lastGuardrailLine
			r.mu.Unlock()
		}
	}
}

func (r *optimizeRun) describeVerdicts(ctx context.Context, c *candidateEval) {
	line := fmt.Sprintf("%s (%s): total %+.2f%%", c.id, c.verdict, -c.gainPct)
	for _, v := range c.rep.Verdicts {
		if v.MeanReductionPct != nil {
			line += fmt.Sprintf("; case %v %s %+.1f%%", v.Case, v.Verdict, -*v.MeanReductionPct)
		} else {
			line += fmt.Sprintf("; case %v %s", v.Case, v.Verdict)
		}
	}
	line += " (latency change, negative = faster)"
	if r.canProfile() && c.rep.ErrorStage == "" && len(r.cfg.Cases) > 0 && ((c.rep.Passed && c.gainPct > 0) || r.sum.Telemetry.ProfileRuns <= 1) {
		profCases := r.selectHotspotCases(c.caseLats)
		reqBackend := strings.TrimSpace(r.cfg.ProfilerBackend)
		effBackend := reqBackend
		gateNote := ""
		if eff := strings.ToLower(reqBackend); eff == "" || eff == "auto" {
			facts := profileGateFacts{
				verdict: strings.ToUpper(strings.TrimSpace(c.verdict)),
			}
			if c.rep.NSpills != nil && *c.rep.NSpills > 0 {
				facts.nSpills = *c.rep.NSpills
			}
			platformHint := strings.TrimSpace(campaignArchName(r.cfg) + " " + r.cfg.Monitor)
			effBackend, gateNote = gateAutoProfilerFacts(platformHint, facts, r.sum.Telemetry.ProfileRuns, false)
		}
		backend, prof, reason := r.runProfile(ctx, c.path, profCases, effBackend)
		if prof != "" && gateNote != "" {
			prof += "\n" + gateNote
		}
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
	r.mu.Lock()
	r.lastCandidateEvidence = line
	r.mu.Unlock()
}
