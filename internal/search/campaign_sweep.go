package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	defaultCampaignSweepTrials = 8
	maxCampaignSweepTrials     = 24
)

// SweepTrialSummary reports one zero-LLM knob assignment screened on the target cases.
type SweepTrialSummary struct {
	ID             string            `json:"id"`
	Params         map[string]string `json:"params,omitempty"`
	CasesEvaluated int               `json:"cases_evaluated,omitempty"`
	T0Passed       bool              `json:"t0_passed"`
	AllCorrect     bool              `json:"all_correct"`
	CornerPassed   bool              `json:"corner_checks_passed"`
	GeomeanSpeedup float64           `json:"geomean_speedup,omitempty"`
	SourcePath     string            `json:"source_path,omitempty"`
	Reason         string            `json:"reason,omitempty"`
}

// CampaignSweepReply is returned by campaign_sweep.
type CampaignSweepReply struct {
	Campaign           string                 `json:"campaign"`
	Mode               string                 `json:"mode"`
	ParentID           string                 `json:"parent_id"`
	BestSourcePath     string                 `json:"best_source_path,omitempty"`
	BestID             string                 `json:"best_id,omitempty"`
	Synthesized        bool                   `json:"synthesized"`
	SelectedVariants   []string               `json:"selected_variants,omitempty"`
	RoutingTable       map[int]string         `json:"routing_table,omitempty"`
	T0LintPassed       bool                   `json:"t0_lint_passed"`
	AllShapesCorrect   bool                   `json:"all_shapes_correct"`
	CornerChecksPassed bool                   `json:"corner_checks_passed"`
	SearchStrategy     string                 `json:"search_strategy,omitempty"`
	PrunedStatic       int                    `json:"pruned_static,omitempty"`
	GeomeanSpeedup     float64                `json:"geomean_speedup,omitempty"`
	ParentSpeedup      float64                `json:"parent_speedup,omitempty"`
	WeightedSOLPct     float64                `json:"weighted_sol_pct,omitempty"`
	Buckets            []BucketPerf           `json:"buckets,omitempty"`
	KnobsDiscovered    []patch.DiscoveredKnob `json:"knobs_discovered,omitempty"`
	SkippedKnobs       []string               `json:"skipped_knobs,omitempty"`
	TrialsEvaluated    int                    `json:"trials_evaluated"`
	TimedOutPartial    bool                   `json:"timed_out_partial,omitempty"`
	Trials             []SweepTrialSummary    `json:"trials,omitempty"`
	PromotedSubmission *SubmissionReply       `json:"promoted_submission,omitempty"`
	Budget             CampaignBudget         `json:"budget"`
	NextStep           string                 `json:"next_step"`
}

// ToolHints implements tools.HintCarrier so MCP and CLI callers receive promoted submission hints.
func (r CampaignSweepReply) ToolHints() []string {
	if r.PromotedSubmission == nil {
		return nil
	}
	return r.PromotedSubmission.ToolHints()
}

type sweepOrigin int

const (
	sweepNormal sweepOrigin = iota
	sweepPreFinish
	sweepAutoBucket
)

// Sweep executes zero-LLM compile knob sweeping and/or Python per-bucket static dispatch router
// synthesis without making any outbound LLM request. Every candidate and synthesized router is
// validated against T0 lint and full-shape correctness + corner probes.
func (s *CampaignService) Sweep(ctx context.Context, a tools.CampaignSweepArgs) (any, error) {
	return s.sweepWithOpts(ctx, a, sweepNormal)
}

func (s *CampaignService) sweepWithOpts(ctx context.Context, a tools.CampaignSweepArgs, origin sweepOrigin) (any, error) {
	internalPreFinish := origin == sweepPreFinish
	internalAutoBucket := origin == sweepAutoBucket
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if err := o.Pump(ctx); err != nil {
		return nil, err
	}
	c, err := o.DB.GetCampaign(ctx, o.ID)
	if err != nil {
		return nil, err
	}
	if c.State != "active" {
		return nil, fmt.Errorf("campaign %q is %s (must be active)", o.ID, c.State)
	}
	if err := o.VerifySealed(ctx); err != nil {
		return nil, err
	}
	if strings.TrimSpace(a.OutPath) != "" {
		if err := s.refuseSealedWrite(ctx, o, a.OutPath); err != nil {
			return nil, fmt.Errorf("out_path: %w", err)
		}
	}
	if !internalPreFinish && o.isGPUOrWallExhausted(ctx, nil) {
		return nil, fmt.Errorf("%w: GPU or wall-clock budget exhausted before sweep", store.ErrBudgetExhausted)
	}

	mode := strings.ToLower(strings.TrimSpace(a.Mode))
	if mode == "" {
		mode = "auto"
	}
	switch mode {
	case "auto", "knobs", "synthesize":
	default:
		return nil, fmt.Errorf("mode %q must be auto, knobs or synthesize", a.Mode)
	}

	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return nil, err
	}
	defer closeAll()

	parentArg := strings.TrimSpace(a.Parent)
	if parentArg == "" {
		if best := r.arch.Best(); best != nil && best.ID != "" {
			parentArg = best.ID
		} else {
			parentArg = "root"
		}
	}
	parentID, parentPath, _, seedBasePath, err := resolveCampaignParent(ctx, o, r.arch, parentArg)
	if err != nil {
		return nil, err
	}
	targetPath := seedBasePath
	if strings.TrimSpace(a.Path) != "" {
		targetPath = a.Path
	}
	baseBytes, err := os.ReadFile(targetPath)
	if err != nil {
		return nil, fmt.Errorf("read sweep source %s: %w", targetPath, err)
	}
	baseSrc := string(baseBytes)
	parentBytes, err := os.ReadFile(parentPath)
	if err != nil {
		return nil, err
	}
	parentSrc := string(parentBytes)
	var knobDiagNote string
	if strings.TrimSpace(a.Path) != "" && parentID != "root" && baseSrc != parentSrc {
		if matchesAblateSubmission(ctx, o.DB, o.ID, baseSrc) || r.rejectDraft(baseSrc) != nil {
			baseSrc = parentSrc
			knobDiagNote = fmt.Sprintf("Workspace %s held a non-promotable or ablation draft; seeded sweep from declared parent %s instead.", filepath.Base(a.Path), parentID)
		}
	}

	maxTrials := defaultCampaignSweepTrials
	if a.MaxTrials != nil && *a.MaxTrials > 0 {
		maxTrials = min(*a.MaxTrials, maxCampaignSweepTrials)
	}

	sweepsDir := filepath.Join(o.Dir, "sweeps")
	if err := os.MkdirAll(sweepsDir, 0o755); err != nil {
		return nil, err
	}

	cases := r.cfg.Cases
	reply := CampaignSweepReply{
		Campaign: o.ID,
		Mode:     mode,
		ParentID: parentID,
	}

	// Screen helper under GPU lock: runs T0 first (zero GPU), then measures all cases on the active route.
	var rootBase, parentBase map[int]float64
	specialists := make([]PythonSpecialist, 0, 12)
	seenCanon := make(map[string]bool)
	seenNative := make(map[string]bool)
	equivKey := func(src string) string {
		if strings.EqualFold(r.ext, ".py") {
			return patch.CanonicalTritonEquivHash(src)
		}
		return patch.CanonicalCodeHash(src)
	}

	// Execute GPU screening under the device lock, bounded by the MCP tool wait budget so
	// compile-heavy knob sweeps return verified partial winners cleanly before the 120s MCP timeout.
	waitBudget := s.wait(a.WaitSeconds)
	if a.WaitSeconds != nil && *a.WaitSeconds == 0 {
		waitBudget = s.wait(nil)
	}
	if internalPreFinish && a.WaitSeconds == nil && waitBudget < MaxToolWait {
		// Pre-finish auto-synthesis runs internally even when a caller set MaxWait tiny
		// only to avoid blocking Finish() on background worker polling.
		waitBudget = MaxToolWait
	}
	var sweepLockWaitMs atomic.Int64
	sweepCtx := proc.WithLockWaitTracker(ctx, &sweepLockWaitMs)
	sweepStart := time.Now()
	// Bound total wall-clock inside sweep to MaxToolWait so adding lock-wait allowance never trips MCP's 120s timeout.
	hardCeiling := sweepStart.Add(max(waitBudget, MaxToolWait))
	effectiveSweepDeadline := func() time.Time {
		d := sweepStart.Add(waitBudget + time.Duration(proc.CurrentLockWaitMillis(sweepCtx))*time.Millisecond)
		if d.After(hardCeiling) {
			return hardCeiling
		}
		return d
	}
	var lockBatchSeq atomic.Int64
	flushSweepLockSpans := func() {
		if o.DB == nil {
			return
		}
		spans := proc.DrainLockWaitSpans(sweepCtx)
		if len(spans) == 0 {
			return
		}
		seq := lockBatchSeq.Add(1)
		prefix := fmt.Sprintf("sweep-lock-%s-%d-%d", o.ID, time.Now().UTC().UnixNano(), seq)
		if merr := o.DB.RecordGPULockWaitSpans(context.WithoutCancel(ctx), o.ID, prefix, "", spans); merr != nil {
			recordEngineRSIFailure(context.WithoutCancel(ctx), o.DB, o.ID, "sweep:lock_wait_meter_failed", merr)
		}
	}
	gpuOrWallExhausted := func() bool {
		if internalPreFinish {
			return false
		}
		return o.isGPUOrWallExhausted(ctx, proc.CurrentLockWaitSpans(sweepCtx))
	}
	budgetReached := func() bool {
		if !time.Now().Before(effectiveSweepDeadline()) {
			reply.TimedOutPartial = true
			return true
		}
		if gpuOrWallExhausted() {
			reply.TimedOutPartial = true
			return true
		}
		return false
	}

	var seedDur time.Duration
	evalCasesSource := func(lctx context.Context, id, src string, params map[string]string, evalCases []int) (SweepTrialSummary, map[int]float64, string, bool) {
		tr := SweepTrialSummary{ID: id, Params: params}
		if rejected := r.rejectDraft(src); rejected != nil {
			tr.T0Passed = false
			b, _ := json.Marshal(rejected)
			tr.Reason = "rejected by T0: " + trimMax(string(b), 400)
			return tr, nil, "", false
		}
		tr.T0Passed = true
		p := filepath.Join(sweepsDir, fmt.Sprintf("%s-%s%s", id, hashContent(src)[:10], r.ext))
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			tr.Reason = err.Error()
			return tr, nil, "", false
		}
		tr.SourcePath = p
		effDeadline := effectiveSweepDeadline()
		if time.Now().After(effDeadline) {
			reply.TimedOutPartial = true
			tr.Reason = "sweep wait_seconds budget reached"
			return tr, nil, "", false
		}
		if gpuOrWallExhausted() {
			reply.TimedOutPartial = true
			tr.Reason = "GPU or wall-clock budget exhausted during sweep"
			return tr, nil, "", false
		}
		trialDeadline := effDeadline
		trialCap := sweepTrialCap(id, seedDur)
		if trialCap > 0 {
			if capEnd := time.Now().Add(trialCap); capEnd.Before(trialDeadline) {
				trialDeadline = capEnd
			}
		}
		callCtx, cancelTrial := context.WithDeadline(lctx, trialDeadline)
		defer cancelTrial()
		tEvalStart := time.Now()
		m, merr := r.measureCases(callCtx, p, evalCases)
		if id == "seed" && merr == nil {
			seedDur = time.Since(tEvalStart)
		}
		if merr != nil {
			reason, partial := classifySweepTrialError(merr, callCtx.Err(), time.Now().Before(effectiveSweepDeadline()), trialCap)
			tr.Reason = reason
			reply.TimedOutPartial = reply.TimedOutPartial || partial
			return tr, nil, "", false
		}
		r.storeSourceTimings(src, m)
		if len(rootBase) == 0 {
			rootBase = r.baselineFor(callCtx, m.route, cases)
		}
		if parentID != "root" && len(parentBase) == 0 {
			_, parentBase = r.parentBaselineFor(callCtx, m.route, parentID, parentSrc, cases)
		}

		lats := make(map[int]float64, len(evalCases))
		var logSum float64
		for _, cid := range evalCases {
			mr, ok := m.results[cid]
			if !ok || !mr.Correct {
				tr.AllCorrect = false
				msg := strings.TrimSpace(strings.Join([]string{mr.CornerError, sanitizerDetail(r.cfg.Verifier, mr), mr.CheckStderr, mr.CompileStderr}, " "))
				tr.Reason = fmt.Sprintf("case %d failed (%s): %s", cid, mr.ErrorStage, trimMax(msg, 240))
				return tr, nil, "", false
			}
			if mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed {
				tr.Reason = trimMax(mr.CornerError, 240)
				return tr, nil, "", false
			}
			if mr.OracleOutPath != "" {
				if okOracle, why := r.auditOracleOut(mr.OracleOutPath); !okOracle {
					tr.AllCorrect = false
					tr.Reason = fmt.Sprintf("case %d failed oracle: %s", cid, trimMax(why, 240))
					return tr, nil, "", false
				}
			}
			us := 0.0
			if mr.GPUEventUs != nil && *mr.GPUEventUs > 0 {
				us = *mr.GPUEventUs
			} else if mr.MedianUs != nil && *mr.MedianUs > 0 {
				us = *mr.MedianUs
			}
			if us <= 0 {
				tr.Reason = fmt.Sprintf("case %d missing positive gpu_event_us", cid)
				return tr, nil, "", false
			}
			lats[cid] = us
			base := rootBase[cid]
			if base <= 0 {
				base = us
			}
			logSum += math.Log(base / us)
		}
		tr.CasesEvaluated = len(evalCases)
		tr.AllCorrect = true
		tr.CornerPassed = true
		tr.GeomeanSpeedup = round3(math.Exp(logSum / float64(len(evalCases))))
		nativeSig := specialistCompiledSig(r.sourceCacheDir(p), m.results)
		return tr, lats, nativeSig, true
	}

	evalOneSource := func(lctx context.Context, id, src string, params map[string]string) (SweepTrialSummary, map[int]float64, string, bool) {
		return evalCasesSource(lctx, id, src, params, cases)
	}

	var bestSrc, bestPath, bestLabel string
	var bestLats map[int]float64
	bestGeo := -1.0
	seenID := make(map[string]bool)

	recordVerified := func(id, src, path, nativeSig string, lats map[int]float64, geo float64) {
		canon := equivKey(src)
		if !seenCanon[canon] && (nativeSig == "" || !seenNative[nativeSig]) {
			if seenID[id] {
				id = fmt.Sprintf("%s-%s", id, hashContent(src)[:6])
			}
			seenID[id] = true
			seenCanon[canon] = true
			if nativeSig != "" {
				seenNative[nativeSig] = true
			}
			specialists = append(specialists, PythonSpecialist{
				ID:              id,
				Source:          src,
				NativeSignature: nativeSig,
				CaseLatenciesUs: lats,
				GeomeanSpeedup:  geo,
			})
		}
		if geo > bestGeo {
			bestGeo = geo
			bestSrc = src
			bestPath = path
			bestLabel = id
			bestLats = lats
		}
	}

	err = r.withDevice(sweepCtx, func(lctx context.Context) error {
		flushSweepLockSpans()
		meterSeq := 0
		lctx = withSweepGPUMeter(lctx, func(elapsed time.Duration) {
			if o.DB == nil {
				return
			}
			meterSeq++
			jid := fmt.Sprintf("sweep-%s-%d-%d", o.ID, time.Now().UTC().UnixNano(), meterSeq)
			if merr := o.DB.RecordSweepGPUMillis(context.WithoutCancel(ctx), o.ID, jid, elapsed.Milliseconds()); merr != nil {
				recordEngineRSIFailure(context.WithoutCancel(ctx), o.DB, o.ID, "sweep:gpu_meter_failed", merr)
			}
		})
		// Seed rootBase from archive cache when synthesize-only has pre-measured specialists!
		if rootCand := r.arch.byID["root"]; rootCand != nil && hasCompleteLatencies(rootCand.CaseLatenciesUs, cases) {
			rootBase = copyCaseLatencies(rootCand.CaseLatenciesUs, cases)
		}
		if len(rootBase) < len(cases) {
			if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
				if rb := extractRootBaseFromSubmissions(subs, cases); len(rb) == len(cases) {
					rootBase = rb
				}
			}
		}
		pairedRootBase := copyCaseLatencies(rootBase, cases)
		// Pre-warm root/parent baselines BEFORE seed and knob01 trials in auto/knobs mode
		// (never override cached paired-T2 baselines in synthesize mode!).
		if mode != "synthesize" && !budgetReached() {
			if prefRoute, hasPref := r.preferredMeasureRoute(); hasPref {
				rem := waitBudget - (time.Since(sweepStart) - time.Duration(proc.CurrentLockWaitMillis(sweepCtx))*time.Millisecond)
				if rem < time.Second {
					rem = time.Second
				}
				preCtx, cancelPre := context.WithTimeout(lctx, rem)
				rootBase = r.baselineFor(preCtx, prefRoute, cases)
				if parentID != "root" && len(rootBase) > 0 && !budgetReached() {
					_, parentBase = r.parentBaselineFor(preCtx, prefRoute, parentID, parentSrc, cases)
				}
				cancelPre()
			}
		}

		// Reuse cached full-shape latencies for the starting source in synthesize mode; measure on GPU otherwise.
		// Never record or screen unrequested PyTorch reference "root" as a T0-passing specialist in synthesize mode.
		if mode == "synthesize" && strings.TrimSpace(a.Path) == "" {
			if pCand := r.arch.byID[parentID]; pCand != nil && parentID != "root" && hasCompleteLatencies(pCand.CaseLatenciesUs, cases) && len(rootBase) > 0 && r.rejectDraft(baseSrc) == nil {
				parentBase = copyCaseLatencies(pCand.CaseLatenciesUs, cases)
				geo := computeCachedGeomean(cases, rootBase, pCand.CaseLatenciesUs)
				recordVerified(parentID, baseSrc, parentPath, specialistCompiledSig(r.sourceCacheDir(parentPath), nil), copyCaseLatencies(pCand.CaseLatenciesUs, cases), geo)
			}
		}
		if bestGeo < 0 && !budgetReached() && !(mode == "synthesize" && parentID == "root" && strings.TrimSpace(a.Path) == "") {
			baseTrial, baseLats, baseSig, ok := evalOneSource(lctx, "seed", baseSrc, nil)
			reply.TrialsEvaluated++
			reply.Trials = append(reply.Trials, baseTrial)
			if ok {
				seedID := parentID
				if equivKey(baseSrc) != equivKey(parentSrc) {
					seedID = "seed"
				}
				recordVerified(seedID, baseSrc, baseTrial.SourcePath, baseSig, baseLats, baseTrial.GeomeanSpeedup)
			} else if mode != "synthesize" && parentID != "root" && baseSrc != parentSrc && !budgetReached() {
				// Workspace file failed seed verification; recover cleanly from the declared parent snapshot.
				baseSrc = parentSrc
				parentTrial, parentLats, parentSig, pok := evalOneSource(lctx, "seed-parent", parentSrc, nil)
				reply.TrialsEvaluated++
				reply.Trials = append(reply.Trials, parentTrial)
				if pok {
					recordVerified(parentID, parentSrc, parentTrial.SourcePath, parentSig, parentLats, parentTrial.GeomeanSpeedup)
					knobDiagNote = fmt.Sprintf("Workspace %s failed seed verification (%s); seeded knob trials from declared parent %s instead.", filepath.Base(a.Path), baseTrial.Reason, parentID)
				}
			}
		}

		// 1. Knob sweep phase (mode == "auto" or "knobs") with two-stage anchor screening when len(cases) > 8.
		if mode == "auto" || mode == "knobs" {
			paramGrid := a.Params
			if len(paramGrid) == 0 {
				knobs := patch.DiscoverKnobs(baseSrc)
				reply.KnobsDiscovered = knobs
				if len(knobs) > 0 {
					paramGrid = make(map[string][]string, min(3, len(knobs)))
					for _, k := range knobs[:min(3, len(knobs))] {
						paramGrid[k.Name] = k.Values
					}
				}
			}
			if len(paramGrid) > 0 && len(a.Params) > 0 {
				filtered := make(map[string][]string, len(paramGrid))
				skipDeadStages := strings.EqualFold(r.ext, ".py") && patch.HasTritonJITWithoutLoops(baseSrc)
				var deadStageKnobs []string
				for _, k := range orderedParamKeys(paramGrid) {
					vals := paramGrid[k]
					if len(vals) == 0 {
						continue
					}
					if skipDeadStages && patch.IsStageKnobName(k) {
						reply.SkippedKnobs = append(reply.SkippedKnobs, k)
						deadStageKnobs = append(deadStageKnobs, k)
						continue
					}
					_, n, perr := patch.ApplyParamOverrides(baseSrc, map[string]string{k: vals[0]})
					if (perr == nil && n > 0) || strings.Contains(baseSrc, "{{"+k+"}}") {
						filtered[k] = vals
					} else {
						reply.SkippedKnobs = append(reply.SkippedKnobs, k)
					}
				}
				paramGrid = filtered
				if len(reply.SkippedKnobs) > 0 {
					var parts []string
					var missingKnobs []string
					deadSet := make(map[string]bool, len(deadStageKnobs))
					for _, dk := range deadStageKnobs {
						deadSet[dk] = true
					}
					for _, sk := range reply.SkippedKnobs {
						if !deadSet[sk] {
							missingKnobs = append(missingKnobs, sk)
						}
					}
					if len(deadStageKnobs) > 0 {
						parts = append(parts, fmt.Sprintf("Skipped knob(s) %v (dead num_stages on loop-free @triton.jit kernel compiles to identical binary; pruned statically). ", deadStageKnobs))
					}
					if len(missingKnobs) > 0 {
						parts = append(parts, fmt.Sprintf("Skipped knob(s) %v (not found as constant or launch kwarg in %s; add explicit kwarg/constant in source first). ", missingKnobs, parentID))
					}
					knobDiagNote = strings.Join(parts, "")
				}
			}
			if protReason := r.checkTuneParams(TuneSpace{Params: paramGrid}); len(paramGrid) > 0 && protReason != "" {
				knobDiagNote += "Knob sweep skipped (" + protReason + "). "
				paramGrid = nil
			}
			if len(paramGrid) > 0 {
				tuneSpace := TuneSpace{Params: paramGrid, MaxTrials: maxTrials}
				anchors := selectAnchorCasesWithSmoke(cases, nil, o.Dir)
				useEagle := totalSpaceSize(tuneSpace) > max(24, 3*maxTrials) && len(orderedParamKeys(paramGrid)) >= 2
				var opt *evo.EagleOptimizer
				var evoSpace evo.Space
				studyID := eagleStudyID("sweep:"+o.ID+":"+parentID, paramGrid, fmt.Sprintf("%s|cases=%v|flush=%d\x00%s", r.cfg.TimingMode, cases, r.cfg.FlushBytes, baseSrc))
				if useEagle {
					var specs []evo.ParamSpec
					for _, k := range orderedParamKeys(paramGrid) {
						vals := paramGrid[k]
						if len(vals) == 0 {
							continue
						}
						specs = append(specs, evo.ParamSpec{
							Name:       k,
							Type:       evo.ParamCategorical,
							Categories: append([]string(nil), vals...),
						})
					}
					evoSpace = evo.Space{Params: specs}
					if eopt, eerr := evo.NewEagleOptimizer(evoSpace, evo.EagleConfig{
						WarmupTrials: min(4, maxTrials),
					}); eerr == nil {
						opt = eopt
						reply.SearchStrategy = "eagle"
						if o.DB != nil {
							_ = opt.LoadFromStore(ctx, o.DB, studyID)
						}
					} else {
						useEagle = false
					}
				}
				if !useEagle {
					reply.SearchStrategy = "grid"
				}
				type anchorHit struct {
					tid     string
					candSrc string
					pmap    map[string]string
					geo     float64
				}
				var hits []anchorHit
				seenAnchor := map[string]bool{}
				const (
					skipNone = iota
					skipInfeasible
					skipDup
				)
				evalCandidate := func(idx int, pmap map[string]string) (obj float64, ok bool, skip int) {
					if okFeas, _ := checkStaticFeasibility(pmap, tuneSpace, r.cfg.ArchSpec); !okFeas {
						reply.PrunedStatic++
						return -1.0, false, skipInfeasible
					}
					candSrc, rerr := renderTemplate(baseSrc, pmap)
					if rerr != nil {
						tid := fmt.Sprintf("knob%02d", idx+1)
						reply.TrialsEvaluated++
						reply.Trials = append(reply.Trials, SweepTrialSummary{
							ID:     tid,
							Params: pmap,
							Reason: rerr.Error(),
						})
						return -1.0, false, skipNone
					}
					canon := equivKey(candSrc)
					if seenCanon[canon] || seenAnchor[canon] {
						return -1.0, false, skipDup
					}
					tid := fmt.Sprintf("knob%02d", idx+1)
					if len(anchors) > 0 && (useEagle || maxTrials > 2) {
						seenAnchor[canon] = true
						tr, _, _, ok := evalCasesSource(lctx, tid+"-anchor", candSrc, pmap, anchors)
						reply.TrialsEvaluated++
						reply.Trials = append(reply.Trials, tr)
						if ok {
							hits = append(hits, anchorHit{tid: tid, candSrc: candSrc, pmap: pmap, geo: tr.GeomeanSpeedup})
							return math.Log(max(tr.GeomeanSpeedup, 1e-6)), true, skipNone
						}
						return -1.0, false, skipNone
					}
					tr, lats, nsig, ok := evalOneSource(lctx, tid, candSrc, pmap)
					reply.TrialsEvaluated++
					reply.Trials = append(reply.Trials, tr)
					if ok {
						recordVerified(tid, candSrc, tr.SourcePath, nsig, lats, tr.GeomeanSpeedup)
						return math.Log(max(tr.GeomeanSpeedup, 1e-6)), true, skipNone
					}
					return -1.0, false, skipNone
				}
				if useEagle && opt != nil {
					attempted := 0
					for guard := 0; guard < maxTrials*4 && attempted < maxTrials; guard++ {
						if budgetReached() {
							break
						}
						trialID, parentFlyID, dna := opt.Suggest()
						pmap := evoSpace.FlattenActive(dna)
						obj, ok, skip := evalCandidate(attempted, pmap)
						if skip == skipDup {
							// Do not mark already-evaluated legal configs as infeasible in Eagle's repulsion pool.
							continue
						}
						if skip == skipInfeasible {
							opt.Update(trialID, parentFlyID, dna, -1.0, false)
							continue
						}
						attempted++
						opt.Update(trialID, parentFlyID, dna, obj, ok)
					}
					if o.DB != nil {
						_ = opt.SaveToStore(ctx, o.DB, studyID)
					}
				} else {
					combos := expandSweepAssignments(baseSrc, paramGrid, maxTrials)
					for idx, pmap := range combos {
						if budgetReached() {
							break
						}
						_, _, _ = evalCandidate(idx, pmap)
					}
				}
				if len(hits) > 0 {
					// Promote top-2 anchor winners to full all-shape verification.
					for i := 0; i < len(hits); i++ {
						for j := i + 1; j < len(hits); j++ {
							if hits[j].geo > hits[i].geo {
								hits[i], hits[j] = hits[j], hits[i]
							}
						}
					}
					for _, h := range hits[:min(2, len(hits))] {
						if budgetReached() {
							break
						}
						if seenCanon[equivKey(h.candSrc)] {
							continue
						}
						tr, lats, nsig, ok := evalOneSource(lctx, h.tid, h.candSrc, h.pmap)
						reply.TrialsEvaluated++
						reply.Trials = append(reply.Trials, tr)
						if ok {
							recordVerified(h.tid, h.candSrc, tr.SourcePath, nsig, lats, tr.GeomeanSpeedup)
						}
					}
				}
			}
		}

		// 2. Harvest additional ledger/archive specialist candidates for per-bucket router synthesis
		// directly reusing already-verified CaseLatenciesUs (zero redundant GPU re-runs!) whenever available.
		if (mode == "auto" || mode == "synthesize") && isSynthesizableExt(r.ext) {
			wanted := make(map[string]bool, len(a.Candidates))
			for _, cid := range a.Candidates {
				wanted[strings.TrimSpace(cid)] = true
			}
			type ledgerSrc struct {
				id         string
				src        string
				path       string
				cachedLats map[int]float64
				fromScore  bool
			}
			var pool []ledgerSrc
			for _, cand := range r.arch.All {
				if cand == nil || (cand.ID == "root" && !wanted["root"]) || (cand.ID != "root" && (!cand.Valid || cand.StaleSource != "" || verify.CanonicalVerdict(cand.Verdict, "") == "INCORRECT" || cand.Verdict == "CHECK_MEASUREMENT")) {
					continue
				}
				if len(wanted) > 0 && !wanted[cand.ID] {
					continue
				}
				cpath := cand.SourcePath
				if cand.ID == "root" && cpath == "" {
					cpath = o.baseline
				}
				if b, rerr := os.ReadFile(cpath); rerr == nil {
					var cl map[int]float64
					if hasCompleteLatencies(cand.CaseLatenciesUs, cases) {
						cl = copyCaseLatencies(cand.CaseLatenciesUs, cases)
					}
					pool = append(pool, ledgerSrc{id: cand.ID, src: string(b), path: cpath, cachedLats: cl, fromScore: true})
				}
			}
			if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
				for _, sub := range subs {
					if sub.ZeroGPUT0 || sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
						continue
					}
					if len(wanted) > 0 && !wanted[sub.ID] {
						continue
					}
					if !submissionPassedCorrectness(sub) || !isSynthesizableSubmissionVerdict(sub, len(cases)) {
						continue
					}
					sp := o.SourcePath(sub.SourceSHA256, sub.SourceExt)
					if b, rerr := os.ReadFile(sp); rerr == nil {
						var cl map[int]float64
						isScore := sub.Purpose == campaign.PurposeScore
						if ac := r.arch.byID[sub.ID]; ac != nil && ac.Valid && ac.StaleSource == "" && hasCompleteLatencies(ac.CaseLatenciesUs, cases) {
							cl = copyCaseLatencies(ac.CaseLatenciesUs, cases)
							isScore = true
						} else if isScore {
							// Only reuse cached ResultJSON latencies from paired T2 score runs!
							// Single-shot warm quick latencies belong to routeResident and must NOT be divided
							// against cold paired-T2 rootBase (which previously caused warm quick latencies to look
							// artificially faster than paired-T2 champions during bucket router synthesis).
							if cl2 := extractSubmissionCaseLatencies(sub.ResultJSON, cases); len(cl2) == len(cases) {
								cl = cl2
							}
						}
						pool = append(pool, ledgerSrc{id: sub.ID, src: string(b), path: sp, cachedLats: cl, fromScore: isScore})
					}
				}
			}
			for _, sib := range s.collectMultiStartSiblingSpecialists(ctx, o, cases, r.ext) {
				if len(wanted) > 0 && !wanted[sib.ID] {
					continue
				}
				sibPath := sib.Path
				if sibPath == "" {
					sibPath = filepath.Join(sweepsDir, fmt.Sprintf("sibling-%s-%s%s", campaignSlug(sib.ID), sib.SourceSHA256[:min(12, len(sib.SourceSHA256))], r.ext))
					if werr := proc.WriteFileAtomic(sibPath, []byte(sib.Source), 0o644); werr != nil {
						return fmt.Errorf("stage sibling specialist %s: %w", sib.ID, werr)
					}
				}
				pool = append(pool, ledgerSrc{
					id:         sib.ID,
					src:        sib.Source,
					path:       sibPath,
					cachedLats: copyCaseLatencies(sib.CaseLatenciesUs, cases),
					fromScore:  true,
				})
			}
			// Sort paired-T2 score records ahead of quick records so canonical deduplication always retains
			// the paired-T2 latency vector when a quick winner was already promoted to score.
			sort.SliceStable(pool, func(i, j int) bool {
				return pool[i].fromScore && !pool[j].fromScore
			})
			allSpecialistsFromScore := len(rootBase) == len(cases)
			var synthT1Root map[int]float64
			for _, item := range pool {
				if seenCanon[equivKey(item.src)] {
					continue
				}
				if item.fromScore && len(item.cachedLats) == len(cases) && len(rootBase) == len(cases) && r.rejectDraft(item.src) == nil {
					latsForSynth := item.cachedLats
					// In auto/knobs mode, rootBase and knob trials are measured on the T1 route while item.cachedLats
					// come from paired-T2 scoring. Project paired-T2 specialist latencies onto rootBase using each
					// case's paired-T2 speedup ratio so T1 vs T2 route offset never skews per-case argmin.
					if mode != "synthesize" && len(pairedRootBase) == len(cases) {
						projected := make(map[int]float64, len(cases))
						for _, cid := range cases {
							if pairedRootBase[cid] > 0 && rootBase[cid] > 0 && item.cachedLats[cid] > 0 {
								projected[cid] = rootBase[cid] * (item.cachedLats[cid] / pairedRootBase[cid])
							} else {
								projected[cid] = item.cachedLats[cid]
							}
						}
						latsForSynth = projected
					}
					geo := computeCachedGeomean(cases, rootBase, latsForSynth)
					recordVerified(item.id, item.src, item.path, specialistCompiledSig(r.sourceCacheDir(item.path), nil), latsForSynth, geo)
					continue
				}
				if budgetReached() {
					break
				}
				allSpecialistsFromScore = false
				tr, lats, nsig, ok := evalOneSource(lctx, item.id, item.src, nil)
				reply.TrialsEvaluated++
				reply.Trials = append(reply.Trials, tr)
				if ok {
					latsForSynth := lats
					// Symmetrically, in synthesize mode rootBase is paired-T2 while a non-scored quick specialist
					// was just measured on T1; project its T1 speedup ratio onto rootBase so routes are never mixed.
					if mode == "synthesize" && len(rootBase) == len(cases) {
						if synthT1Root == nil {
							if prefRoute, hasPref := r.preferredMeasureRoute(); hasPref {
								synthT1Root = r.baselineFor(lctx, prefRoute, cases)
							}
						}
						if len(synthT1Root) == len(cases) {
							projected := make(map[int]float64, len(cases))
							for _, cid := range cases {
								if synthT1Root[cid] > 0 && rootBase[cid] > 0 && lats[cid] > 0 {
									projected[cid] = rootBase[cid] * (lats[cid] / synthT1Root[cid])
								} else {
									projected[cid] = lats[cid]
								}
							}
							latsForSynth = projected
						}
					}
					geo := computeCachedGeomean(cases, rootBase, latsForSynth)
					if geo <= 0 {
						geo = tr.GeomeanSpeedup
					}
					recordVerified(item.id, item.src, tr.SourcePath, nsig, latsForSynth, geo)
				}
			}

			// Attempt per-bucket static router synthesis across all verified specialists (Python or native C/CUDA/MACA).
			if !budgetReached() {
				var wlRep adapter.WorkloadReport
				if wb, werr := os.ReadFile(filepath.Join(o.Dir, "workloads.json")); werr == nil {
					_ = json.Unmarshal(wb, &wlRep)
				}
				var (
					router  PythonRouterResult
					okSynth bool
					serr    error
				)
				if strings.EqualFold(r.ext, ".py") {
					router, okSynth, serr = SynthesizePythonBucketRouter(cases, rootBase, wlRep.Cases, specialists)
				} else {
					wlCases := wlRep.Cases
					if len(wlCases) < len(cases) {
						wlCases = fallbackNativeWorkloadCases(cases, r.cfg.CaseWorkloads, r.cfg.CaseFeatures)
					}
					router, okSynth, serr = synthesizeNativeBucketRouter(r.ext, cases, rootBase, wlCases, specialists)
				}
				if serr == nil && okSynth && !budgetReached() {
					synthTrial, synthLats, _, okVerify := evalOneSource(lctx, "bucket-router", router.Source, nil)
					reply.TrialsEvaluated++
					reply.Trials = append(reply.Trials, synthTrial)
					// When every specialist comes from paired-T2 ledger caches, router.ExpectedGeomean and bestGeo
					// share the paired-T2 route while synthTrial was screened on single-shot T1 purely for
					// T0 + full-shape correctness + corner verification. Never let a noisy warm T1 synthTrial
					// override a paired-T2 ExpectedGeomean that failed to beat bestGeo*1.015 on the matched T2 route!
					effectiveSynthGeo := synthTrial.GeomeanSpeedup
					if allSpecialistsFromScore {
						effectiveSynthGeo = router.ExpectedGeomean
					}
					if okVerify && router.ExpectedGeomean > bestGeo*1.015 {
						byID := make(map[string]map[int]float64, len(specialists))
						for _, sp := range specialists {
							byID[sp.ID] = sp.CaseLatenciesUs
						}
						routedLats := make(map[int]float64, len(cases))
						completeRouted := true
						for _, cid := range cases {
							vid := router.CaseToVariantID[cid]
							if u := byID[vid][cid]; u > 0 {
								routedLats[cid] = u
							} else {
								completeRouted = false
								break
							}
						}
						if completeRouted {
							effectiveSynthGeo = router.ExpectedGeomean
							synthLats = routedLats
						}
					}
					// Promote synthesized router only when it passes T0 + all shapes + corners and beats best single variant
					// by >= 1.5% (preventing 700+ line homogeneous routers from overfitting single-run measurement noise).
					if okVerify && effectiveSynthGeo > bestGeo*1.015 {
						bestGeo = effectiveSynthGeo
						bestSrc = router.Source
						bestPath = synthTrial.SourcePath
						bestLabel = "bucket-router"
						bestLats = synthLats
						reply.Synthesized = true
						reply.SelectedVariants = router.SelectedIDs
						reply.RoutingTable = router.CaseToVariantID
					}
				}
			}
		}
		return nil
	})
	flushSweepLockSpans()
	if err != nil {
		return nil, err
	}

	budget, berr := o.budget(ctx)
	if berr != nil {
		return nil, berr
	}
	reply.Budget = budget

	if bestSrc == "" || len(bestLats) == 0 {
		reply.NextStep = knobDiagNote + "No valid candidate passed T0 and full-shape correctness during sweep; inspect trials[].reason."
		return reply, nil
	}

	if strings.TrimSpace(a.OutPath) != "" {
		if err := os.MkdirAll(filepath.Dir(a.OutPath), 0o755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(a.OutPath, []byte(bestSrc), 0o644); err != nil {
			return nil, err
		}
		bestPath = a.OutPath
	}

	reply.BestID = bestLabel
	reply.BestSourcePath = bestPath
	reply.T0LintPassed = true
	reply.AllShapesCorrect = true
	reply.CornerChecksPassed = true
	reply.GeomeanSpeedup = bestGeo

	if len(parentBase) > 0 {
		var pLog float64
		var pCnt int
		for _, cid := range cases {
			if pb, cu := parentBase[cid], bestLats[cid]; pb > 0 && cu > 0 {
				pLog += math.Log(pb / cu)
				pCnt++
			}
		}
		if pCnt > 0 {
			reply.ParentSpeedup = round3(math.Exp(pLog / float64(pCnt)))
		}
	} else {
		reply.ParentSpeedup = bestGeo
	}

	buckets, wsol, _ := ComputeBucketPerf(cases, rootBase, parentBase, bestLats, r.solFloorsUs(), r.cfg.CaseWeights)
	if len(buckets) > 0 {
		reply.Buckets = buckets
		reply.WeightedSOLPct = math.Round(wsol*10000) / 100
	}

	partialPrefix := knobDiagNote
	if reply.TimedOutPartial {
		partialPrefix += "Sweep reached wait_seconds budget and returned best verified partial result. "
	}
	// Persist all verified specialist components and the winning draft into content-addressed campaign_sources
	// so synthesized routers never reference ephemeral sweeps/knobXX files missing from the audit ledger.
	specialistSHA := make(map[string]string, len(specialists))
	for _, sp := range specialists {
		if sp.Source == "" {
			continue
		}
		tmpSp := filepath.Join(sweepsDir, fmt.Sprintf("persist-%s-%s%s", campaignSlug(sp.ID), hashContent(sp.Source)[:10], r.ext))
		if werr := os.WriteFile(tmpSp, []byte(sp.Source), 0o644); werr != nil {
			return nil, fmt.Errorf("persist specialist %s: %w", sp.ID, werr)
		}
		sha, ext, perr := o.StoreSourceRole(ctx, tmpSp, "sweep_specialist")
		if remErr := os.Remove(tmpSp); remErr != nil && !errors.Is(remErr, os.ErrNotExist) {
			fmt.Fprintf(os.Stderr, "warning: remove temp specialist %s: %v\n", tmpSp, remErr)
		}
		if perr != nil {
			return nil, fmt.Errorf("store specialist %s: %w", sp.ID, perr)
		}
		specialistSHA[sp.ID] = sha
		if serr := o.SealFiles(ctx, o.SourcePath(sha, ext)); serr != nil {
			return nil, fmt.Errorf("seal specialist %s: %w", sp.ID, serr)
		}
	}
	if bestPath != "" {
		sha, ext, perr := o.StoreSourceRole(ctx, bestPath, "sweep_winner")
		if perr != nil {
			return nil, fmt.Errorf("store sweep winner %s: %w", bestLabel, perr)
		}
		if serr := o.SealFiles(ctx, o.SourcePath(sha, ext)); serr != nil {
			return nil, fmt.Errorf("seal sweep winner %s: %w", bestLabel, serr)
		}
	}

	shouldPromote := (reply.Synthesized && reply.ParentSpeedup > 1.01) || (!reply.Synthesized && reply.ParentSpeedup >= 1.015)
	if a.Promote && equivKey(bestSrc) != equivKey(parentSrc) && shouldPromote {
		fam := "knob_sweep"
		hyp := fmt.Sprintf("Zero-LLM knob sweep winner %s (%.3fx geomean, %.3fx vs parent)", bestLabel, bestGeo, reply.ParentSpeedup)
		var cParents []store.ConstituentParent
		var evRefs []string
		if reply.Synthesized {
			fam = "bucket_router_synthesis"
			hyp = fmt.Sprintf("Zero-LLM Python per-bucket static router over %v (%.3fx geomean)", reply.SelectedVariants, bestGeo)
			casesByVar := make(map[string][]int)
			for cid, vid := range reply.RoutingTable {
				casesByVar[vid] = append(casesByVar[vid], cid)
			}
			for _, vid := range reply.SelectedVariants {
				cs := casesByVar[vid]
				slices.Sort(cs)
				cParents = append(cParents, store.ConstituentParent{
					ParentID:     vid,
					SourceSHA256: specialistSHA[vid],
					Cases:        cs,
				})
				evRefs = append(evRefs, "synth_parent:"+vid)
			}
		}
		var waitPtr *int
		if a.WaitSeconds != nil && *a.WaitSeconds > 0 {
			scoreWaitSec := max(30, int(time.Until(effectiveSweepDeadline())/time.Second))
			if capSec := int(s.wait(nil) / time.Second); capSec > 0 && scoreWaitSec > capSec {
				scoreWaitSec = capSec
			}
			waitPtr = &scoreWaitSec
		}
		internalOpts := submitInternalOpts{
			constituentParents:    cParents,
			workspacePath:         strings.TrimSpace(a.Path),
			skipWorkspaceRegister: strings.TrimSpace(a.Path) == "",
		}
		if internalPreFinish && reply.Synthesized {
			internalOpts.quotaExempt = true
			internalOpts.exemptReason = store.ExemptPreFinishSynth
		} else if internalAutoBucket && reply.Synthesized {
			internalOpts.quotaExempt = true
			internalOpts.exemptReason = store.ExemptAutoBucketSynth
		}
		subRaw, serr := s.submitWithOpts(ctx, tools.CampaignSubmitArgs{
			Campaign:     o.ID,
			Path:         bestPath,
			Parent:       parentID,
			Purpose:      campaign.PurposeScore,
			Family:       fam,
			Hypothesis:   hyp,
			EvidenceRefs: evRefs,
			WaitSeconds:  waitPtr,
		}, internalOpts)
		if errors.Is(serr, store.ErrBudgetExhausted) {
			reply.NextStep = partialPrefix + "Not promoted: " + serr.Error() // the measured table is still worth reading
			return reply, nil
		}
		if serr != nil {
			return nil, serr
		}
		subRep := subRaw.(SubmissionReply)
		reply.PromotedSubmission = &subRep
		reply.Budget = subRep.Budget
		if subRep.State == store.SubmissionDone {
			var vr struct {
				Verdict string `json:"verdict"`
			}
			_ = json.Unmarshal(subRep.Result, &vr)
			reply.NextStep = partialPrefix + fmt.Sprintf("Promoted submission %s finished with verdict=%s (no campaign_result call needed).", subRep.ID, vr.Verdict)
		} else {
			reply.NextStep = partialPrefix + "Call campaign_result with submission=" + subRep.ID + " to await official paired T2 confirmation."
		}
		return reply, nil
	}
	if a.Promote && equivKey(bestSrc) != equivKey(parentSrc) && !shouldPromote {
		reply.NextStep = partialPrefix + fmt.Sprintf("Sweep candidate %s did not beat parent %s by >1.5%% (parent_speedup=%.3fx); skipped score submission to preserve quota.", bestLabel, parentID, reply.ParentSpeedup)
		return reply, nil
	}
	if !reply.Synthesized && (bestLabel == parentID || equivKey(bestSrc) == equivKey(parentSrc)) {
		reply.NextStep = partialPrefix + fmt.Sprintf("No knob trial improved over %s; skipped score submission. Make a structural edit via campaign_submit(parent=%q, purpose=\"quick\", auto_promote=true).", parentID, parentID)
		return reply, nil
	}

	reply.NextStep = partialPrefix + fmt.Sprintf("Submit %s with campaign_submit(path=%q, parent=%q, purpose=\"score\") to lock in official paired T2 promotion.", bestLabel, bestPath, parentID)
	return reply, nil
}
