package search

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func firstQuickCompilerLog(r adapter.MeasureResult) string {
	if r.PtxasRaw != "" {
		return r.PtxasRaw
	}
	return r.CompileStderr
}

func positiveMetricOrFallback(ptr *int, fallback uint64) (int, bool) {
	if ptr != nil && *ptr > 0 {
		return *ptr, true
	}
	if fallback > 0 {
		return int(fallback), true
	}
	return 0, false
}

func derefUint64(p *uint64) uint64 {
	if p == nil {
		return 0
	}
	return *p
}

func raiseQuickMaxInt(dst **int, cand *int) {
	if cand != nil && (*dst == nil || *cand > **dst) {
		v := *cand
		*dst = &v
	}
}

func raiseQuickMaxInt64(dst **int64, cand *int64) {
	if cand != nil && (*dst == nil || *cand > **dst) {
		v := *cand
		*dst = &v
	}
}

func (r *optimizeRun) fillQuickCompilerStats(cases []int, m caseMeasurements, maxRegs, maxSpills **int, maxShared **int64) {
	if r.cfg.Verifier == nil {
		return
	}
	seenLog := make(map[string]bool, len(cases))
	for _, cid := range cases {
		log := firstQuickCompilerLog(m.results[cid])
		if log == "" || seenLog[log] {
			continue
		}
		seenLog[log] = true
		if cd, err := r.cfg.Verifier.ParseCompilerDiag(log, 4); err == nil {
			regs, spills, smem := funnel.ExtractCompilerResourceStats(cd)
			raiseQuickMaxInt(maxRegs, regs)
			raiseQuickMaxInt(maxSpills, spills)
			raiseQuickMaxInt64(maxShared, smem)
		}
	}
}

func (r *optimizeRun) singleRouteEarlyStopReason(mr adapter.MeasureResult, ablate bool) string {
	if mr.ErrorStage == "compile" {
		return "not run: the source does not compile"
	}
	if ablate {
		return ""
	}
	if !mr.Correct {
		return "not run: earlier case failed correctness check"
	}
	if mr.OracleOutPath != "" {
		if okOracle, _ := r.auditOracleOut(mr.OracleOutPath); !okOracle {
			return "not run: earlier case failed oracle check"
		}
	}
	return ""
}

func (r *optimizeRun) quickCompileFailureReport(draftPath string, cases []int, dRes map[int]adapter.MeasureResult) (map[string]any, bool) {
	for _, cid := range cases {
		dr, ok := dRes[cid]
		if !ok || ((dr.CompileOK == nil || *dr.CompileOK) && dr.ErrorStage != "candidate_oom") {
			continue
		}
		m := caseMeasurements{
			route:   routeSingle,
			results: map[int]adapter.MeasureResult{cid: failCompileResult(dr)},
			missing: missingOtherCases(cases, cid, "not run: the source does not compile"),
		}
		return r.quickEvalReport(draftPath, cases, m, nil, "", nil), true
	}
	return nil, false
}

func failCompileResult(dr adapter.MeasureResult) adapter.MeasureResult {
	dr.Correct = false
	if dr.ErrorStage == "" {
		dr.ErrorStage = "compile"
	}
	return dr
}

func missingOtherCases(cases []int, failed int, why string) map[int]string {
	out := make(map[int]string, max(0, len(cases)-1))
	for _, cid := range cases {
		if cid != failed {
			out[cid] = why
		}
	}
	return out
}

func buildQuickCliffMap(cases []int, totalCases int, dr adapter.MeasureResult, rd verify.ResourceDiffReport, gateRep funnel.ISAGateReport) map[string]any {
	reason := "resource cliff pre-gate blocked candidate: " + gateRep.Summary
	rep := map[string]any{
		"passed":      false,
		"all_cases":   false,
		"subset_only": len(cases) < totalCases,
		"verdict":     "RESOURCE_CLIFF",
		"stage":       "PREFLIGHT",
		"error_stage": "resource_cliff",
		"reason":      reason,
		"errors":      gateRep.Reasons(),
		"gate":        map[string]any{"all_correct": false, "cases_passed": 0, "cases_total": len(cases)},
		"diag_hint":   reason + " Eliminate register/local stack spills before timing (keep full #pragma unroll on inner loops indexing register fragment arrays frag[i]; shrink live state via wave D-split or outer dynamic K-tiling).",
	}
	if v, ok := positiveMetricOrFallback(dr.NRegs, derefUint64(rd.CandidateRegs)); ok {
		rep["n_regs"] = v
	}
	if v, ok := positiveMetricOrFallback(dr.NSpills, rd.CandidateSpillBytes); ok {
		rep["n_spills"] = v
	}
	if dr.SharedBytes != nil && *dr.SharedBytes > 0 {
		rep["shared_bytes"] = *dr.SharedBytes
	} else if rd.CandidateSmemBytes > 0 {
		rep["shared_bytes"] = int64(rd.CandidateSmemBytes)
	}
	return rep
}

func (r *optimizeRun) compileUnlocked(ctx context.Context, path string, cases []int) (map[int]adapter.MeasureResult, error) {
	res, _, err := r.cfg.Adapter.CompileResults(adapter.MultiMeasureRequest{
		Ctx:         ctx,
		DeviceIndex: r.defaultDev,
		SourcePath:  path,
		Cases:       cases,
		Mode:        "public",
		Seed:        r.cfg.EffectiveSeed(),
		CacheRoot:   r.sourceCacheDir(path),
	})
	return res, err
}

func (r *optimizeRun) quickResourceCliffReport(ctx context.Context, src string, cases []int, dRes, cRes map[int]adapter.MeasureResult) (map[string]any, bool) {
	sc := r.cfg.BuildScreenConfig(ctx, "")
	if r.cfg.Verifier == nil {
		return nil, false
	}
	for _, cid := range cases {
		candLog, ctrlLog := firstQuickCompilerLog(dRes[cid]), firstQuickCompilerLog(cRes[cid])
		if candLog == "" || ctrlLog == "" {
			continue
		}
		tpb := funnel.InferThreadsPerBlock(src, candLog, r.cfg.ArchSpec, sc.ISAGate.ThreadsPerBlock)
		rd, rerr := r.cfg.Verifier.DiffCompilerResources(ctrlLog, candLog, r.cfg.ArchSpec, tpb, nil)
		if rerr != nil {
			continue
		}
		if gateRep := funnel.EvaluateResourceCliff(&rd, r.cfg.ArchSpec, sc.ISAGate); gateRep.Blocked {
			return buildQuickCliffMap(cases, len(r.cfg.Cases), dRes[cid], rd, gateRep), true
		}
	}
	return nil, false
}

func (r *optimizeRun) precompileQuickBeforeLock(ctx context.Context, draftPath, src string, cases []int) (map[string]any, bool, error) {
	if r.cfg.T1Resident != nil || r.cfg.Adapter == nil || !r.cfg.Adapter.CanPrecompileUnlocked() || len(cases) == 0 {
		return nil, false, nil
	}
	dRes, derr := r.compileUnlocked(ctx, draftPath, cases)
	if derr != nil {
		return nil, false, derr
	}
	var cRes map[int]adapter.MeasureResult
	if strings.TrimSpace(r.cfg.ControlPath) != "" {
		var cerr error
		if cRes, cerr = r.compileUnlocked(ctx, r.cfg.ControlPath, cases); stopsRun(ctx, cerr) {
			return nil, false, cerr
		}
		for _, cid := range cases {
			if cr := cRes[cid]; cr.CompileOK != nil && !*cr.CompileOK {
				return nil, false, adapter.ControlFault(cid, cr)
			}
		}
	}
	if rep, failed := r.quickCompileFailureReport(draftPath, cases, dRes); failed {
		return rep, true, nil
	}
	rep, blocked := r.quickResourceCliffReport(ctx, src, cases, dRes, cRes)
	return rep, blocked, nil
}

func microFailureQuickMap(mrep harness.MicroEvalReport) map[string]any {
	verdict, errorStage := "FAIL_CHECK", "check"
	if mrep.NotBuilt {
		verdict, errorStage = "FAIL_COMPILE", "compile"
	}
	return map[string]any{
		"passed":                   false,
		"verdict":                  verdict,
		"stage":                    "T1_MICRO",
		"error_stage":              errorStage,
		"failed_micro_case":        mrep.FailedCase,
		"failed_micro_cases":       mrep.FailedCases,
		"passed_micro_cases":       mrep.PassedCases,
		"violated_precondition_id": mrep.ViolatedPreconditionID,
		"precondition_statement":   mrep.PreconditionStatement,
		"micro_diagnostic":         mrep.Diagnostic,
		"errors":                   []string{mrep.SummaryLine()},
	}
}

func (r *optimizeRun) checkQuickMicroBeforePrecompile(ctx context.Context, draftPath, src string) (map[string]any, bool) {
	if r.opContract == nil {
		return nil, false
	}
	if len(r.opContract.MicroCases) == 0 {
		mrep, merr := harness.RunMicroCounterexamples(ctx, r.opContract, r.cfg.ControlPath, draftPath, r.sharedCache)
		if merr != nil {
			recordEngineRSIFailure(context.WithoutCancel(ctx), r.ledgerDB, r.campaignID, "contract:micro_eval_error", merr)
			return nil, false
		}
		if !mrep.Passed {
			return microFailureQuickMap(mrep), true
		}
		return nil, false
	}
	if r.opContract.ControlVerifiedSHA == "" {
		return nil, false
	}
	return matchVerifiedStaticPrecondition(r.opContract.Preconditions, src)
}

func matchVerifiedStaticPrecondition(preconditions []harness.PreconditionSpec, src string) (map[string]any, bool) {
	for _, p := range preconditions {
		if strings.TrimSpace(p.StaticPattern) == "" {
			continue
		}
		re, cerr := regexp.Compile(p.StaticPattern)
		if cerr != nil || re.MatchString(src) != p.StaticMustNotMatch {
			continue
		}
		diag := fmt.Sprintf("candidate missed required static pattern /%s/", p.StaticPattern)
		if p.StaticMustNotMatch {
			diag = fmt.Sprintf("candidate matched forbidden static pattern /%s/", p.StaticPattern)
		}
		return microFailureQuickMap(harness.MicroEvalReport{
			Passed:                 false,
			Stage:                  "static",
			ViolatedPreconditionID: p.ID,
			PreconditionStatement:  p.Statement,
			Diagnostic:             diag,
		}), true
	}
	return nil, false
}

// evalQuick is the short check. It leaves no trace in the archive or the memory.
func (r *optimizeRun) evalQuick(ctx context.Context, src string, cases []int) (store.SubmissionOutcome, error) {
	start := time.Now()
	rejected, t0Warnings := r.rejectDraftWithWarnings(src, false)
	if rejected != nil {
		so, err := doneOutcome(false, start, rejected)
		so.ZeroGPUT0 = true
		so.GPUMillis = 0
		return so, err
	}
	draft, err := r.writeToolDraft(src)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	if microRep, blocked := r.checkQuickMicroBeforePrecompile(ctx, draft, src); blocked {
		if len(t0Warnings) > 0 {
			microRep["t0_warnings"] = t0Warnings
		}
		so, oerr := doneOutcome(false, start, microRep)
		so.GPUMillis = 0
		return so, oerr
	}
	if preRep, blocked, perr := r.precompileQuickBeforeLock(ctx, draft, src, cases); perr != nil {
		if stopsRun(ctx, perr) {
			return store.SubmissionOutcome{}, perr
		}
	} else if blocked {
		if len(t0Warnings) > 0 {
			preRep["t0_warnings"] = t0Warnings
		}
		so, oerr := doneOutcome(false, start, preRep)
		so.GPUMillis = 0
		return so, oerr
	}
	start = time.Now()
	r.loadBaselineProfile(ctx, true)
	var rep map[string]any
	err = r.withDevice(ctx, func(lctx context.Context) error {
		rep, err = r.measureDraft(lctx, draft, src, cases)
		return err
	})
	switch {
	case stopsRun(ctx, err):
		return store.SubmissionOutcome{}, err
	case err != nil:
		errRep := map[string]any{
			"passed": false, "verdict": "EVALUATION_ERROR", "errors": []string{clipMiddle(err.Error(), 2000)},
		}
		if len(t0Warnings) > 0 {
			errRep["t0_warnings"] = t0Warnings
		}
		return doneOutcome(true, start, errRep)
	case rep["verdict"] == "PASS_UNTIMED":
		return store.SubmissionOutcome{}, fmt.Errorf("%w: the baseline has no timing on cases %v", adapter.ErrInfra, cases)
	}
	if len(t0Warnings) > 0 {
		rep["t0_warnings"] = t0Warnings
	}
	return doneOutcome(rep["passed"] == true, start, rep)
}

func sweepTrialCap(id string, seedDur time.Duration) time.Duration {
	if id == "seed" || id == "bucket-router" {
		return 0
	}
	if seedDur > 0 {
		return max(18*time.Second, min(35*time.Second, 4*seedDur))
	}
	return 25 * time.Second
}

func classifySweepTrialError(merr, ctxErr error, beforeSweepDeadline bool, trialCap time.Duration) (reason string, timedOutPartial bool) {
	if errors.Is(merr, context.DeadlineExceeded) || errors.Is(ctxErr, context.DeadlineExceeded) {
		if beforeSweepDeadline && trialCap > 0 {
			return fmt.Sprintf("trial exceeded %.0fs compile/eval cap (likely register spill)", trialCap.Seconds()), false
		}
		return "sweep wait_seconds budget reached during trial evaluation", true
	}
	return trimMax(merr.Error(), 300), false
}
