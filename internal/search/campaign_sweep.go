package search

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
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
	if !internalPreFinish {
		if preBudget, berr := o.budget(ctx); berr == nil {
			if (preBudget.MaxGPUSeconds != nil && preBudget.GPUSecondsUsed >= *preBudget.MaxGPUSeconds) ||
				(preBudget.MaxWallSeconds != nil && preBudget.WallSecondsUsed >= *preBudget.MaxWallSeconds) {
				return nil, fmt.Errorf("%w: GPU or wall-clock budget exhausted before sweep", store.ErrBudgetExhausted)
			}
		}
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
	parentID, parentPath, err := findParent(r.arch, o.baseline, parentArg)
	if err != nil {
		return nil, err
	}
	targetPath := parentPath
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
			targetPath = parentPath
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
	var activeRoute measureRoute
	specialists := make([]PythonSpecialist, 0, 12)
	seenCanon := make(map[string]bool)
	seenNative := make(map[string]bool)
	equivKey := func(src string) string {
		if strings.EqualFold(r.ext, ".py") {
			return CanonicalPythonKernelEquivHash(src)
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
	sweepDeadline := time.Now().Add(waitBudget)
	gpuOrWallExhausted := func() bool {
		if internalPreFinish || (o.contract.MaxGPUMillis == nil && o.contract.MaxWallMillis == nil) {
			return false
		}
		if b, berr := o.budget(ctx); berr == nil {
			if (b.MaxGPUSeconds != nil && b.GPUSecondsUsed >= *b.MaxGPUSeconds) ||
				(b.MaxWallSeconds != nil && b.WallSecondsUsed >= *b.MaxWallSeconds) {
				return true
			}
			// Check exact millisecond limits directly so sub-second caps are enforced.
			if u, uerr := o.DB.GetCampaignUsage(ctx, o.ID); uerr == nil {
				if (o.contract.MaxGPUMillis != nil && u.GPUMillis >= *o.contract.MaxGPUMillis) ||
					(o.contract.MaxWallMillis != nil && u.WallMillis >= *o.contract.MaxWallMillis) {
					return true
				}
			}
		}
		return false
	}
	budgetReached := func() bool {
		if time.Now().After(sweepDeadline) {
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
		callCtx := lctx
		var cancelTrial context.CancelFunc
		if time.Now().After(sweepDeadline) {
			reply.TimedOutPartial = true
			tr.Reason = "sweep wait_seconds budget reached"
			return tr, nil, "", false
		}
		if gpuOrWallExhausted() {
			reply.TimedOutPartial = true
			tr.Reason = "GPU or wall-clock budget exhausted during sweep"
			return tr, nil, "", false
		}
		trialDeadline := sweepDeadline
		trialCap := time.Duration(0)
		if id != "seed" {
			trialCap = 25 * time.Second
			if seedDur > 0 {
				trialCap = max(18*time.Second, min(35*time.Second, 4*seedDur))
			}
			if capEnd := time.Now().Add(trialCap); capEnd.Before(trialDeadline) {
				trialDeadline = capEnd
			}
		}
		callCtx, cancelTrial = context.WithDeadline(lctx, trialDeadline)
		defer cancelTrial()
		tEvalStart := time.Now()
		m, merr := r.measureCases(callCtx, p, evalCases)
		if id == "seed" && merr == nil {
			seedDur = time.Since(tEvalStart)
		}
		if merr != nil {
			if errors.Is(merr, context.DeadlineExceeded) || errors.Is(callCtx.Err(), context.DeadlineExceeded) {
				if !time.Now().Before(sweepDeadline) {
					reply.TimedOutPartial = true
					tr.Reason = "sweep wait_seconds budget reached during trial evaluation"
				} else if trialCap > 0 {
					tr.Reason = fmt.Sprintf("trial exceeded %.0fs compile/eval cap (likely register spill)", trialCap.Seconds())
				} else {
					reply.TimedOutPartial = true
					tr.Reason = "sweep wait_seconds budget reached during trial evaluation"
				}
				return tr, nil, "", false
			}
			tr.Reason = trimMax(merr.Error(), 300)
			return tr, nil, "", false
		}
		activeRoute = m.route
		r.storeSourceTimings(src, m)
		if len(rootBase) == 0 {
			rootBase = r.baselineFor(callCtx, m.route, cases)
		}
		if parentID != "root" && len(parentBase) == 0 {
			_, parentBase = r.parentBaselineFor(callCtx, m.route, parentID, parentSrc, cases)
		}

		lats := make(map[int]float64, len(evalCases))
		cornerOK := true
		var logSum float64
		for _, cid := range evalCases {
			mr, ok := m.results[cid]
			if !ok || !mr.Correct {
				tr.AllCorrect = false
				if mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed {
					cornerOK = false
				}
				msg := strings.TrimSpace(strings.Join([]string{mr.CornerError, sanitizerDetail(r.cfg.Verifier, mr), mr.CheckStderr, mr.CompileStderr}, " "))
				tr.Reason = fmt.Sprintf("case %d failed (%s): %s", cid, mr.ErrorStage, trimMax(msg, 240))
				return tr, nil, "", false
			}
			if mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed {
				cornerOK = false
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
		tr.CornerPassed = cornerOK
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

	recordVerified := func(id, src, path, nativeSig string, lats map[int]float64, geo float64) {
		canon := equivKey(src)
		if !seenCanon[canon] && (nativeSig == "" || !seenNative[nativeSig]) {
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

	var sweepLockWaitMs atomic.Int64
	err = r.withDevice(proc.WithLockWaitTracker(ctx, &sweepLockWaitMs), func(lctx context.Context) error {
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
		// Pre-warm root/parent baselines BEFORE seed and knob01 trials in auto/knobs mode
		// (never override cached paired-T2 baselines in synthesize mode!).
		if mode != "synthesize" && !budgetReached() {
			if prefRoute, hasPref := r.preferredMeasureRoute(); hasPref {
				preCtx, cancelPre := context.WithDeadline(lctx, sweepDeadline)
				rootBase = r.baselineFor(preCtx, prefRoute, cases)
				if parentID != "root" && len(rootBase) > 0 && !budgetReached() {
					_, parentBase = r.parentBaselineFor(preCtx, prefRoute, parentID, parentSrc, cases)
				}
				cancelPre()
				if len(rootBase) > 0 {
					activeRoute = prefRoute
				}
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
				recordVerified(parentID, baseSrc, baseTrial.SourcePath, baseSig, baseLats, baseTrial.GeomeanSpeedup)
			} else if mode != "synthesize" && parentID != "root" && baseSrc != parentSrc && !budgetReached() {
				// Workspace file failed seed verification; recover cleanly from the declared parent snapshot.
				baseSrc = parentSrc
				targetPath = parentPath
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
					candSrc := renderTemplate(baseSrc, pmap)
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
				if cand == nil || (cand.ID == "root" && !wanted["root"]) || (cand.ID != "root" && (!cand.Valid || cand.StaleSource != "")) {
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
					v := resultVerdict(sub)
					if len(wanted) == 0 && v != "GAIN" && v != "PASS_FASTER" && v != "PASS_SLOWER_ON_TAIL" && v != "PASS_SLOWER_THAN_PARENT" && v != "PASS_SLOWER" && v != "REGRESSION_VS_PARENT" && !((v == "REGRESSION" || v == "NOISY" || v == "INCONCLUSIVE") && isCorrectMixedScoreResult(sub.ResultJSON, len(cases))) {
						continue
					}
					sp := o.SourcePath(sub.SourceSHA256, sub.SourceExt)
					if b, rerr := os.ReadFile(sp); rerr == nil {
						var cl map[int]float64
						isScore := sub.Purpose == campaign.PurposeScore
						if ac := r.arch.byID[sub.ID]; ac != nil && hasCompleteLatencies(ac.CaseLatenciesUs, cases) {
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
			// Sort paired-T2 score records ahead of quick records so canonical deduplication always retains
			// the paired-T2 latency vector when a quick winner was already promoted to score.
			sort.SliceStable(pool, func(i, j int) bool {
				return pool[i].fromScore && !pool[j].fromScore
			})
			allSpecialistsFromScore := len(rootBase) == len(cases)
			for _, item := range pool {
				if seenCanon[equivKey(item.src)] {
					continue
				}
				if item.fromScore && len(item.cachedLats) == len(cases) && len(rootBase) == len(cases) && r.rejectDraft(item.src) == nil {
					geo := computeCachedGeomean(cases, rootBase, item.cachedLats)
					recordVerified(item.id, item.src, item.path, specialistCompiledSig(r.sourceCacheDir(item.path), nil), item.cachedLats, geo)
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
					recordVerified(item.id, item.src, tr.SourcePath, nsig, lats, tr.GeomeanSpeedup)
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
		_ = activeRoute
		return nil
	})
	if waited := sweepLockWaitMs.Load(); waited > 0 && o.DB != nil {
		jid := fmt.Sprintf("sweep-lock-%s-%d", o.ID, time.Now().UTC().UnixNano())
		if merr := o.DB.RecordGPULockWaitMillis(context.WithoutCancel(ctx), o.ID, jid, waited); merr != nil {
			recordEngineRSIFailure(context.WithoutCancel(ctx), o.DB, o.ID, "sweep:lock_wait_meter_failed", merr)
		}
	}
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
		if os.WriteFile(tmpSp, []byte(sp.Source), 0o644) == nil {
			if sha, ext, perr := o.StoreSourceRole(ctx, tmpSp, "sweep_specialist"); perr == nil {
				specialistSHA[sp.ID] = sha
				_ = o.SealFiles(ctx, o.SourcePath(sha, ext))
			}
			_ = os.Remove(tmpSp)
		}
	}
	if bestPath != "" {
		if sha, ext, perr := o.StoreSourceRole(ctx, bestPath, "sweep_winner"); perr == nil {
			_ = o.SealFiles(ctx, o.SourcePath(sha, ext))
		}
	}

	shouldPromote := (reply.Synthesized && reply.ParentSpeedup > 1.01) || (!reply.Synthesized && reply.ParentSpeedup >= 1.015)
	if a.Promote && patch.CanonicalCodeHash(bestSrc) != patch.CanonicalCodeHash(parentSrc) && shouldPromote {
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
			scoreWaitSec := max(30, int(time.Until(sweepDeadline)/time.Second))
			if capSec := int(s.wait(nil) / time.Second); capSec > 0 && scoreWaitSec > capSec {
				scoreWaitSec = capSec
			}
			waitPtr = &scoreWaitSec
		}
		internalOpts := submitInternalOpts{
			constituentParents: cParents,
		}
		if internalPreFinish && reply.Synthesized {
			internalOpts.quotaExempt = true
			internalOpts.exemptReason = "pre_finish_synth"
		} else if internalAutoBucket && reply.Synthesized {
			internalOpts.quotaExempt = true
			internalOpts.exemptReason = "auto_bucket_synth"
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
	if a.Promote && patch.CanonicalCodeHash(bestSrc) != patch.CanonicalCodeHash(parentSrc) && !shouldPromote {
		reply.NextStep = partialPrefix + fmt.Sprintf("Sweep candidate %s did not beat parent %s by >1.5%% (parent_speedup=%.3fx); skipped score submission to preserve quota.", bestLabel, parentID, reply.ParentSpeedup)
		return reply, nil
	}
	if !reply.Synthesized && (bestLabel == parentID || patch.CanonicalCodeHash(bestSrc) == patch.CanonicalCodeHash(parentSrc)) {
		reply.NextStep = partialPrefix + fmt.Sprintf("No knob trial improved over %s; skipped score submission. Make a structural edit via campaign_submit(parent=%q, purpose=\"quick\", auto_promote=true).", parentID, parentID)
		return reply, nil
	}

	reply.NextStep = partialPrefix + fmt.Sprintf("Submit %s with campaign_submit(path=%q, parent=%q, purpose=\"score\") to lock in official paired T2 promotion.", bestLabel, bestPath, parentID)
	return reply, nil
}

// expandSweepAssignments generates up to maxTrials distinct parameter assignments prioritizing
// single-knob coordinate perturbations around the current source before multi-knob combinations.
func expandSweepAssignments(baseSrc string, params map[string][]string, maxTrials int) []map[string]string {
	keys := orderedParamKeys(params)
	if len(keys) == 0 || maxTrials <= 0 {
		return nil
	}
	var out []map[string]string
	seen := map[string]bool{patch.CanonicalCodeHash(baseSrc): true}
	add := func(m map[string]string) {
		if len(out) >= maxTrials {
			return
		}
		rendered := renderTemplate(baseSrc, m)
		h := patch.CanonicalCodeHash(rendered)
		if seen[h] {
			return
		}
		seen[h] = true
		cp := make(map[string]string, len(m))
		for k, v := range m {
			cp[k] = v
		}
		out = append(out, cp)
	}

	// 1. Coordinate perturbations (one knob at a time) so high-leverage knobs are tested cleanly first.
	for _, k := range keys {
		for _, v := range params[k] {
			add(map[string]string{k: v})
			if len(out) >= maxTrials {
				return out
			}
		}
	}
	// 2. Full grid combinations up to maxTrials.
	for _, combo := range expandGrid(TuneSpace{Params: params, MaxTrials: maxTrials * 2}) {
		add(combo)
		if len(out) >= maxTrials {
			break
		}
	}
	return out
}

func hasCompleteLatencies(lats map[int]float64, cases []int) bool {
	if len(lats) == 0 || len(cases) == 0 {
		return false
	}
	for _, cid := range cases {
		u := lats[cid]
		if u <= 0 || math.IsNaN(u) || math.IsInf(u, 0) {
			return false
		}
	}
	return true
}

func copyCaseLatencies(lats map[int]float64, cases []int) map[int]float64 {
	out := make(map[int]float64, len(cases))
	for _, cid := range cases {
		out[cid] = lats[cid]
	}
	return out
}

func computeCachedGeomean(cases []int, rootBase, lats map[int]float64) float64 {
	if len(cases) == 0 {
		return 0
	}
	var logSum float64
	for _, cid := range cases {
		u := lats[cid]
		b := rootBase[cid]
		if b <= 0 {
			b = u
		}
		if u > 0 {
			logSum += math.Log(b / u)
		}
	}
	return round3(math.Exp(logSum / float64(len(cases))))
}

func extractSubmissionCaseLatencies(resultJSON string, cases []int) map[int]float64 {
	if strings.TrimSpace(resultJSON) == "" {
		return nil
	}
	var doc struct {
		CaseUs json.RawMessage `json:"case_us"`
		Cases  []struct {
			Case        int     `json:"case"`
			GPUEventUs  float64 `json:"gpu_event_us"`
			CandidateUs float64 `json:"candidate_us"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil || (len(doc.Cases) == 0 && len(doc.CaseUs) == 0) {
		return nil
	}
	m := make(map[int]float64, max(len(doc.Cases), len(cases)))
	if len(doc.CaseUs) > 0 {
		var cuMap map[int]float64
		if json.Unmarshal(doc.CaseUs, &cuMap) == nil {
			for cid, u := range cuMap {
				if u > 0 {
					m[cid] = u
				}
			}
		} else {
			var cuStr string
			if json.Unmarshal(doc.CaseUs, &cuStr) == nil {
				for tok := range strings.FieldsSeq(cuStr) {
					k, v, ok := strings.Cut(tok, ":")
					if !ok {
						continue
					}
					cid, err1 := strconv.Atoi(k)
					u, err2 := strconv.ParseFloat(strings.TrimSuffix(v, "us"), 64)
					if err1 == nil && err2 == nil && u > 0 {
						m[cid] = u
					}
				}
			}
		}
	}
	for _, row := range doc.Cases {
		u := row.GPUEventUs
		if u <= 0 {
			u = row.CandidateUs
		}
		if u > 0 {
			m[row.Case] = u
		}
	}
	if !hasCompleteLatencies(m, cases) {
		return nil
	}
	return copyCaseLatencies(m, cases)
}

func extractRootBaseFromSubmissions(subs []store.Submission, cases []int) map[int]float64 {
	for i := len(subs) - 1; i >= 0; i-- {
		sub := subs[i]
		if sub.Purpose != campaign.PurposeScore || sub.State != store.SubmissionDone || strings.TrimSpace(sub.ResultJSON) == "" {
			continue
		}
		var doc struct {
			Cases []struct {
				Case       int     `json:"case"`
				BaselineUs float64 `json:"baseline_us"`
			} `json:"cases"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &doc) != nil || len(doc.Cases) < len(cases) {
			continue
		}
		m := make(map[int]float64, len(doc.Cases))
		for _, row := range doc.Cases {
			if row.BaselineUs > 0 {
				m[row.Case] = row.BaselineUs
			}
		}
		if hasCompleteLatencies(m, cases) {
			return copyCaseLatencies(m, cases)
		}
	}
	return nil
}

func isCorrectMixedScoreResult(resultJSON string, numCases int) bool {
	if strings.TrimSpace(resultJSON) == "" || numCases <= 0 {
		return false
	}
	var doc struct {
		Cases []struct {
			Case        int     `json:"case"`
			Verdict     string  `json:"verdict"`
			GPUEventUs  float64 `json:"gpu_event_us"`
			CandidateUs float64 `json:"candidate_us"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil || len(doc.Cases) < numCases {
		return false
	}
	hasGain := false
	for _, row := range doc.Cases {
		v := strings.ToUpper(strings.TrimSpace(row.Verdict))
		if v == "INCORRECT" || v == "CHECK_MEASUREMENT" {
			return false
		}
		if row.GPUEventUs <= 0 && row.CandidateUs <= 0 {
			return false
		}
		if v == "GAIN" {
			hasGain = true
		}
	}
	return hasGain
}

// specialistCompiledSig extracts a deterministic compiled device-code (.text/.hsaco/.cubin/.ptx)
// digest from cacheDir when present, or falls back to non-trivial adapter NativeSignatures.
func specialistCompiledSig(cacheDir string, runRes map[int]adapter.MeasureResult) string {
	if cacheDir != "" {
		if info, err := os.Stat(cacheDir); err == nil && info.IsDir() {
			var parts []string
			_ = filepath.WalkDir(cacheDir, func(p string, d fs.DirEntry, werr error) error {
				if werr != nil || d.IsDir() {
					return nil
				}
				name := strings.ToLower(d.Name())
				if strings.Contains(name, "utils") || strings.Contains(name, "launcher") {
					return nil
				}
				ext := filepath.Ext(name)
				switch ext {
				case ".hsaco", ".cubin", ".fatbin", ".ptx", ".amdgcn", ".so":
					if sig, serr := adapter.NativeArtifactSignature(p); serr == nil && sig != "" {
						parts = append(parts, ext+":"+sig)
					}
				}
				return nil
			})
			if len(parts) > 0 {
				sort.Strings(parts)
				sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
				return "artifact:" + hex.EncodeToString(sum[:])
			}
		}
	}
	if len(runRes) > 0 {
		var cids []int
		for cid := range runRes {
			cids = append(cids, cid)
		}
		sort.Ints(cids)
		var sigs []string
		for _, cid := range cids {
			mr := runRes[cid]
			if mr.NativeSignature == nil || strings.TrimSpace(*mr.NativeSignature) == "" {
				continue
			}
			ns := strings.TrimSpace(*mr.NativeSignature)
			// Ignore mock signatures that simply echo the source SHA prefix.
			if len(mr.SourceSHA256) >= 8 && strings.Contains(ns, mr.SourceSHA256[:8]) {
				continue
			}
			sigs = append(sigs, fmt.Sprintf("%d:%s", cid, ns))
		}
		if len(sigs) == len(runRes) {
			sum := sha256.Sum256([]byte(strings.Join(sigs, "|")))
			return "run:" + hex.EncodeToString(sum[:])
		}
	}
	return ""
}

func matchesAblateSubmission(ctx context.Context, db *store.DB, campaignID, src string) bool {
	if db == nil || strings.TrimSpace(src) == "" {
		return false
	}
	sha := hashContent(src)
	subs, err := db.ListSubmissions(ctx, campaignID, "")
	if err != nil {
		return false
	}
	for _, sub := range subs {
		if sub.Purpose == campaign.PurposeAblate && sub.SourceSHA256 == sha {
			return true
		}
	}
	return false
}

func isAncestorInArchive(arch *Archive, ancestorID, nodeID string) bool {
	if arch == nil || ancestorID == "" || nodeID == "" {
		return false
	}
	if ancestorID == nodeID {
		return true
	}
	seen := make(map[string]bool, 8)
	cur := nodeID
	for cur != "" && !seen[cur] {
		seen[cur] = true
		cand, ok := arch.byID[cur]
		if !ok || cand == nil {
			break
		}
		if cand.ParentID == ancestorID {
			return true
		}
		cur = cand.ParentID
	}
	return false
}
