package search

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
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
	T0Passed       bool              `json:"t0_passed"`
	AllCorrect     bool              `json:"all_correct"`
	CornerPassed   bool              `json:"corner_checks_passed"`
	GeomeanSpeedup float64           `json:"geomean_speedup,omitempty"`
	SourcePath     string            `json:"source_path,omitempty"`
	Reason         string            `json:"reason,omitempty"`
}

// CampaignSweepReply is returned by campaign_sweep.
type CampaignSweepReply struct {
	Campaign           string                  `json:"campaign"`
	Mode               string                  `json:"mode"`
	ParentID           string                  `json:"parent_id"`
	BestSourcePath     string                  `json:"best_source_path,omitempty"`
	BestID             string                  `json:"best_id,omitempty"`
	Synthesized        bool                    `json:"synthesized"`
	SelectedVariants   []string                `json:"selected_variants,omitempty"`
	RoutingTable       map[int]string          `json:"routing_table,omitempty"`
	T0LintPassed       bool                    `json:"t0_lint_passed"`
	AllShapesCorrect   bool                    `json:"all_shapes_correct"`
	CornerChecksPassed bool                    `json:"corner_checks_passed"`
	GeomeanSpeedup     float64                 `json:"geomean_speedup,omitempty"`
	ParentSpeedup      float64                 `json:"parent_speedup,omitempty"`
	WeightedSOLPct     float64                 `json:"weighted_sol_pct,omitempty"`
	Buckets            []BucketPerf            `json:"buckets,omitempty"`
	KnobsDiscovered    []patch.DiscoveredKnob  `json:"knobs_discovered,omitempty"`
	TrialsEvaluated    int                     `json:"trials_evaluated"`
	Trials             []SweepTrialSummary     `json:"trials,omitempty"`
	PromotedSubmission *SubmissionReply        `json:"promoted_submission,omitempty"`
	Budget             CampaignBudget          `json:"budget"`
	NextStep           string                  `json:"next_step"`
}

// Sweep executes zero-LLM compile knob sweeping and/or Python per-bucket static dispatch router
// synthesis without making any outbound LLM request. Every candidate and synthesized router is
// validated against T0 lint and full-shape correctness + corner probes.
func (s *CampaignService) Sweep(ctx context.Context, a tools.CampaignSweepArgs) (any, error) {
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

	evalOneSource := func(lctx context.Context, id, src string, params map[string]string) (SweepTrialSummary, map[int]float64, bool) {
		tr := SweepTrialSummary{ID: id, Params: params}
		if rejected := r.rejectDraft(src); rejected != nil {
			tr.T0Passed = false
			b, _ := json.Marshal(rejected)
			tr.Reason = "rejected by T0: " + trimMax(string(b), 400)
			return tr, nil, false
		}
		tr.T0Passed = true
		p := filepath.Join(sweepsDir, fmt.Sprintf("%s-%s%s", id, hashContent(src)[:10], r.ext))
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			tr.Reason = err.Error()
			return tr, nil, false
		}
		tr.SourcePath = p
		m, merr := r.measureCases(lctx, p, cases)
		if merr != nil {
			tr.Reason = trimMax(merr.Error(), 300)
			return tr, nil, false
		}
		activeRoute = m.route
		r.storeSourceTimings(src, m)
		if len(rootBase) == 0 {
			rootBase = r.baselineFor(lctx, m.route, cases)
		}
		if parentID != "root" && len(parentBase) == 0 {
			_, parentBase = r.parentBaselineFor(lctx, m.route, parentID, parentSrc, cases)
		}

		lats := make(map[int]float64, len(cases))
		cornerOK := true
		var logSum float64
		for _, cid := range cases {
			mr, ok := m.results[cid]
			if !ok || !mr.Correct {
				tr.AllCorrect = false
				if mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed {
					cornerOK = false
				}
				msg := strings.TrimSpace(strings.Join([]string{mr.CornerError, mr.CheckStderr, mr.CompileStderr}, " "))
				tr.Reason = fmt.Sprintf("case %d failed (%s): %s", cid, mr.ErrorStage, trimMax(msg, 240))
				return tr, nil, false
			}
			if mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed {
				cornerOK = false
				tr.Reason = trimMax(mr.CornerError, 240)
				return tr, nil, false
			}
			us := 0.0
			if mr.GPUEventUs != nil && *mr.GPUEventUs > 0 {
				us = *mr.GPUEventUs
			} else if mr.MedianUs != nil && *mr.MedianUs > 0 {
				us = *mr.MedianUs
			}
			if us <= 0 {
				tr.Reason = fmt.Sprintf("case %d missing positive gpu_event_us", cid)
				return tr, nil, false
			}
			lats[cid] = us
			base := rootBase[cid]
			if base <= 0 {
				base = us
			}
			logSum += math.Log(base / us)
		}
		tr.AllCorrect = true
		tr.CornerPassed = cornerOK
		tr.GeomeanSpeedup = round3(math.Exp(logSum / float64(len(cases))))
		return tr, lats, true
	}

	var bestSrc, bestPath, bestLabel string
	var bestLats map[int]float64
	bestGeo := -1.0

	recordVerified := func(id, src, path string, lats map[int]float64, geo float64) {
		canon := CanonicalCodeHash(src)
		if !seenCanon[canon] {
			seenCanon[canon] = true
			specialists = append(specialists, PythonSpecialist{
				ID:              id,
				Source:          src,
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

	// Execute GPU screening under the device lock.
	err = r.withDevice(ctx, func(lctx context.Context) error {
		// Always evaluate the starting source first so we have a same-route anchor.
		baseTrial, baseLats, ok := evalOneSource(lctx, "seed", baseSrc, nil)
		reply.TrialsEvaluated++
		reply.Trials = append(reply.Trials, baseTrial)
		if ok {
			recordVerified(parentID, baseSrc, baseTrial.SourcePath, baseLats, baseTrial.GeomeanSpeedup)
		}

		// 1. Knob sweep phase (mode == "auto" or "knobs").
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
			if len(paramGrid) > 0 && r.checkTuneParams(TuneSpace{Params: paramGrid}) == "" {
				combos := expandSweepAssignments(baseSrc, paramGrid, maxTrials)
				for idx, pmap := range combos {
					if okFeas, _ := checkStaticFeasibility(pmap, TuneSpace{Params: paramGrid}, r.cfg.ArchSpec); !okFeas {
						continue
					}
					candSrc := renderTemplate(baseSrc, pmap)
					canon := CanonicalCodeHash(candSrc)
					if seenCanon[canon] {
						continue
					}
					tid := fmt.Sprintf("knob%02d", idx+1)
					tr, lats, ok := evalOneSource(lctx, tid, candSrc, pmap)
					reply.TrialsEvaluated++
					reply.Trials = append(reply.Trials, tr)
					if ok {
						recordVerified(tid, candSrc, tr.SourcePath, lats, tr.GeomeanSpeedup)
					}
				}
			}
		}

		// 2. Harvest additional ledger/archive specialist candidates for per-bucket router synthesis.
		if (mode == "auto" || mode == "synthesize") && strings.EqualFold(r.ext, ".py") {
			wanted := make(map[string]bool, len(a.Candidates))
			for _, cid := range a.Candidates {
				wanted[strings.TrimSpace(cid)] = true
			}
			type ledgerSrc struct {
				id  string
				src string
			}
			var pool []ledgerSrc
			for _, cand := range r.arch.All {
				if cand == nil || cand.ID == "root" || !cand.Valid || cand.StaleSource != "" {
					continue
				}
				if len(wanted) > 0 && !wanted[cand.ID] {
					continue
				}
				if b, rerr := os.ReadFile(cand.SourcePath); rerr == nil {
					pool = append(pool, ledgerSrc{id: cand.ID, src: string(b)})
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
					if len(wanted) == 0 && v != "GAIN" && v != "PASS_FASTER" && v != "PASS_SLOWER_ON_TAIL" && v != "PASS_SLOWER_THAN_PARENT" && v != "REGRESSION_VS_PARENT" {
						continue
					}
					if b, rerr := os.ReadFile(o.SourcePath(sub.SourceSHA256, sub.SourceExt)); rerr == nil {
						pool = append(pool, ledgerSrc{id: sub.ID, src: string(b)})
					}
				}
			}
			for _, item := range pool {
				if seenCanon[CanonicalCodeHash(item.src)] {
					continue
				}
				tr, lats, ok := evalOneSource(lctx, item.id, item.src, nil)
				reply.TrialsEvaluated++
				reply.Trials = append(reply.Trials, tr)
				if ok {
					recordVerified(item.id, item.src, tr.SourcePath, lats, tr.GeomeanSpeedup)
				}
			}

			// Attempt Python per-bucket static router synthesis across all verified specialists!
			var wlRep adapter.WorkloadReport
			if wb, werr := os.ReadFile(filepath.Join(o.Dir, "workloads.json")); werr == nil {
				_ = json.Unmarshal(wb, &wlRep)
			}
			if router, okSynth, serr := SynthesizePythonBucketRouter(cases, rootBase, wlRep.Cases, specialists); serr == nil && okSynth {
				synthTrial, synthLats, okVerify := evalOneSource(lctx, "bucket-router", router.Source, nil)
				reply.TrialsEvaluated++
				reply.Trials = append(reply.Trials, synthTrial)
				// Promote synthesized router whenever it passes T0 + all shapes + corners and beats best single variant!
				if okVerify && synthTrial.GeomeanSpeedup > bestGeo {
					bestGeo = synthTrial.GeomeanSpeedup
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
		_ = activeRoute
		return nil
	})
	if err != nil {
		return nil, err
	}

	budget, berr := o.budget(ctx)
	if berr != nil {
		return nil, berr
	}
	reply.Budget = budget

	if bestSrc == "" || len(bestLats) == 0 {
		reply.NextStep = "No valid candidate passed T0 and full-shape correctness during sweep; inspect trials[].reason."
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

	if a.Promote && CanonicalCodeHash(bestSrc) != CanonicalCodeHash(parentSrc) {
		fam := "knob_sweep"
		hyp := fmt.Sprintf("Zero-LLM knob sweep winner %s (%.3fx geomean)", bestLabel, bestGeo)
		if reply.Synthesized {
			fam = "bucket_router_synthesis"
			hyp = fmt.Sprintf("Zero-LLM Python per-bucket static router over %v (%.3fx geomean)", reply.SelectedVariants, bestGeo)
		}
		subRaw, serr := s.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign:   o.ID,
			Path:       bestPath,
			Parent:     parentID,
			Purpose:    campaign.PurposeScore,
			Family:     fam,
			Hypothesis: hyp,
		})
		if serr != nil {
			return nil, serr
		}
		subRep := subRaw.(SubmissionReply)
		reply.PromotedSubmission = &subRep
		reply.Budget = subRep.Budget
		reply.NextStep = "Call campaign_result with submission=" + subRep.ID + " to await official paired T2 confirmation."
		return reply, nil
	}

	reply.NextStep = fmt.Sprintf("Submit %s with campaign_submit(path=%q, parent=%q, purpose=\"score\") to lock in official paired T2 promotion.", bestLabel, bestPath, parentID)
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
	seen := map[string]bool{CanonicalCodeHash(baseSrc): true}
	add := func(m map[string]string) {
		if len(out) >= maxTrials {
			return
		}
		rendered := renderTemplate(baseSrc, m)
		h := CanonicalCodeHash(rendered)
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
