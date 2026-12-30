package search

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type SubmissionNextState struct {
	ParentID              string                    `json:"parent_id"`
	ParentPath            string                    `json:"parent_path,omitempty"`
	BestID                string                    `json:"best_id,omitempty"`
	BestGainPct           float64                   `json:"best_gain_vs_baseline_pct,omitempty"`
	DominantBound         string                    `json:"dominant_bound,omitempty"`
	PhysicalRooflinePct   float64                   `json:"physical_roofline_pct,omitempty"`
	SaturatedBuckets      []string                  `json:"saturated_buckets,omitempty"`
	LaggingCases          []int                     `json:"lagging_cases,omitempty"`
	ComplementaryWinCases []int                     `json:"complementary_win_cases,omitempty"`
	SynthesisHeadroomPct  float64                   `json:"synthesis_headroom_pct,omitempty"`
	ArchivePivot          *ArchivePivotSuggestion   `json:"archive_pivot,omitempty"`
	ResidualDiagnosis     *datarsi.TeacherDiagnosis `json:"residual_diagnosis,omitempty"`
	HotspotProfile        string                    `json:"hotspot_profile,omitempty"`
	ProfileTier           string                    `json:"profile_tier,omitempty"`
	TeamDelta             []string                  `json:"team_delta,omitempty"`
	RoutedTier            string                    `json:"routed_tier,omitempty"`
	OwnedBucketCases      []int                     `json:"owned_bucket_cases,omitempty"`
	OwnedBucketLabel      string                    `json:"owned_bucket_label,omitempty"`
	OwnedBucketBestID     string                    `json:"owned_bucket_best_id,omitempty"`
	OwnedBucketGainPct    float64                   `json:"owned_bucket_gain_pct,omitempty"`
	AutoSynthesizedID     string                    `json:"auto_synthesized_id,omitempty"`
}

// SubmissionReply is the reply of Submit and Result.
type SubmissionReply struct {
	SubmissionView
	Created          *bool                `json:"created,omitempty"`            // false: this source was submitted before
	FusedEdits       int                  `json:"fused_edits,omitempty"`        // number of surgical inline edits fused into submit
	FusedAppliedFrom string               `json:"fused_applied_from,omitempty"` // "workspace" or "parent" when inline edits applied
	PatchEconomy     string               `json:"patch_economy,omitempty"`      // compact warning when inline edits echoed excessive unchanged lines
	AutoPromotedFrom string               `json:"auto_promoted_from,omitempty"` // quick submission ID that auto-promoted to free score
	AutoPromoteError string               `json:"auto_promote_error,omitempty"` // explicit reason when auto_promote=true failed instead of silently dropping
	HotspotProfile   string               `json:"hotspot_profile,omitempty"`    // captured profiler hotspot & lowered-IR diagnosis
	IRPath           string               `json:"ir_path,omitempty"`            // lowered IR/asm artifact for this candidate (for on-demand diag_ir)
	ParentIRPath     string               `json:"parent_ir_path,omitempty"`     // parent lowered IR/asm artifact (for contrastive diag_ir)
	StuckBroken      bool                 `json:"stuck_broken,omitempty"`       // true: duplicate/ABAB loop intercepted at zero quota
	EscapeParentID   string               `json:"escape_parent_id,omitempty"`   // recommended parent when StuckBreaker triggers
	NextState        *SubmissionNextState `json:"next_state,omitempty"`
	ParentDelta      string               `json:"parent_delta,omitempty"` // registers, spills and speed next to the parent's
	RelatedEpisodes  []RelatedEpisode     `json:"related_episodes,omitempty"`
	Budget           CampaignBudget       `json:"budget"`
	NextStep         string               `json:"next_step"`
	hints            []string
}

// ToolHints implements tools.HintCarrier so MCP hosts receive Just-in-Time guidance in a separate <hint> block.
func (r SubmissionReply) ToolHints() []string { return r.hints }

func (o *openCampaign) hasAdapterCompileStep() bool {
	if strings.TrimSpace(o.spec.AdapterSpec) == "" {
		return false
	}
	specPath := o.spec.AdapterSpec
	if !filepath.IsAbs(specPath) {
		specPath = filepath.Join(o.Dir, specPath)
	}
	raw, err := os.ReadFile(specPath)
	if err != nil {
		raw, _ = os.ReadFile(o.spec.AdapterSpec)
	}
	if len(raw) == 0 {
		return false
	}
	var spec adapter.CmdAdapterSpec
	if json.Unmarshal(raw, &spec) != nil {
		return false
	}
	return len(spec.CompileCmd) > 0
}

func dirHasSuffix(dir, suffix string) bool {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), suffix) {
			return true
		}
	}
	return false
}

func (o *openCampaign) liveSubmissionPhase(s store.Submission) string {
	if s.State == store.SubmissionQueued {
		return "queued"
	}
	if s.State != store.SubmissionRunning {
		return ""
	}
	sharedRoot := filepath.Join(o.Dir, "eval", "shared-caches")
	case0 := 0
	if len(o.spec.Optimize.Cases) > 0 {
		case0 = o.spec.Optimize.Cases[0]
	}
	shortSHA := func(sha string) string {
		if len(sha) > 16 {
			return sha[:16]
		}
		return sha
	}
	candLeaf := "cache-" + shortSHA(s.SourceSHA256)
	candDir := filepath.Join(sharedRoot, candLeaf)
	ctrlDir := filepath.Join(sharedRoot, "cache-"+shortSHA(o.contract.BaselineSHA256))
	if dirHasSuffix(candDir, ".lock") || dirHasSuffix(ctrlDir, ".lock") {
		return "compiling"
	}
	if o.hasAdapterCompileStep() {
		if (o.contract.BaselineSHA256 != "" && funnel.FindArtifactInCache(ctrlDir, case0) == "") ||
			(s.SourceSHA256 != "" && funnel.FindArtifactInCache(candDir, case0) == "") {
			return "compiling"
		}
	}
	evalStateDir := filepath.Join(sharedRoot, ".karsi-eval-"+candLeaf)
	if s.Purpose != campaign.PurposeAblate && o.spec.AdapterSpec != "" && !dirHasSuffix(evalStateDir, ".ok") {
		return "checking"
	}
	if s.Purpose == campaign.PurposeScore {
		return "timing_paired"
	}
	return "timing"
}

func (o *openCampaign) reply(ctx context.Context, s store.Submission) (SubmissionReply, error) {
	budget, err := o.budget(ctx)
	out := SubmissionReply{SubmissionView: viewSubmission(s), Budget: budget}
	if !s.Terminal() {
		out.Phase = o.liveSubmissionPhase(s)
	}
	switch {
	case !s.Terminal():
		out.NextStep = fmt.Sprintf("Still %s (phase=%s, elapsed=%.1fs; gpu_ms updates when timing completes). Call campaign_result with submission=%s to wait for the result — no need to inspect OS processes.", s.State, out.Phase, out.ElapsedSec, s.ID)
	case s.State == store.SubmissionInfra:
		out.NextStep = "The environment failed, not your kernel, and the submission was not charged. Read reason, then submit the same file again."
	case s.State == store.SubmissionVoid:
		out.NextStep = "Not judged and not charged; reason says why."
	case budget.Exhausted:
		out.NextStep = o.budgetSpentStep()
	case s.Retryable && s.Purpose == campaign.PurposeScore:
		out.NextStep = "The measurement was not conclusive. You may submit the same file once more, or go on with another change."
	case s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER":
		out.NextStep = "Correct and faster, but a quick result does not count. Submit the same file with purpose=score to make it the best candidate."
		if o.archBestIsRoot(ctx) {
			out.NextStep += " (No scored champion yet: promote with purpose=score now or pass auto_promote=true on quick so gains count.)"
		}
	case resultVerdict(s) == "ABLATION_TIMED":
		out.NextStep = "max_gain_pct is the most that a faster version of this stage can gain. If it is large, optimize the stage in the parent source and test it with purpose=quick; if it is small or not resolved, work on another stage. The ablated file is no candidate."
	case resultVerdict(s) == "ABLATION_FAILED":
		out.NextStep = "The ablated file did not run, so this stage has no upper bound yet. Fix the stub so that it compiles and terminates, then submit it with purpose=ablate again."
	case s.Purpose == campaign.PurposeScore && (resultVerdict(s) == "REGRESSION" || resultVerdict(s) == "REGRESSION_VS_PARENT"):
		if mixedMsg := mixedEffectNextStep(s); mixedMsg != "" {
			out.NextStep = mixedMsg
		} else {
			out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
		}
	default:
		out.NextStep = "Fix or extend this source and submit again, or call campaign_next for another direction."
	}
	isTritonBase := strings.EqualFold(filepath.Ext(o.baseline), ".py")
	spillLead := func(nSpills int) string {
		stat := "nonzero register spills"
		if nSpills > 0 {
			stat = fmt.Sprintf("n_spills=%d", nSpills)
		}
		if isTritonBase {
			return fmt.Sprintf("[PRIORITY SPILL FIX: %s -> 0 via dynamic K/reduction tiling; NEVER use tl.static_range] ", stat)
		}
		return fmt.Sprintf("[PRIORITY SPILL FIX: %s -> 0 via outer dynamic K-tiling or wave D-split; keep full #pragma unroll on frag[i] loops] ", stat)
	}
	var doneSpillHint string
	var doneSpillCheck bool
	if s.Terminal() && s.State == store.SubmissionDone {
		var allSubs []store.Submission
		if o.DB != nil {
			allSubs, _ = o.DB.ListSubmissions(ctx, o.ID, "")
		}
		out.NextState = o.computeInlineNextState(ctx, s)
		out.ParentDelta = parentDelta(s, allSubs)
		if candIR := findCachedIRForSHA(o.Dir, s.SourceSHA256); candIR != "" {
			out.IRPath = candIR
		}
		if parentSHA := lookupParentSHA(o, s.ParentID, allSubs); parentSHA != "" && parentSHA != s.SourceSHA256 {
			if parentIR := findCachedIRForSHA(o.Dir, parentSHA); parentIR != "" {
				out.ParentIRPath = parentIR
			}
		}
		nSpills, nRegs, hasSpill := extractSubmissionSpillFacts(s)
		doneSpillCheck = hasSpill
		if hasSpill {
			doneSpillHint = formatSpillEliminationHint(s.ID, nSpills, nRegs, isTritonBase, campaignArchName(o.spec.Optimize))
		}
		verdict, _, diag := parseSubmissionDiag(s)
		slowerStreak := rsi.TrailingSlowerStreak(allSubs)
		if s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER" && hasSpill {
			out.NextStep = spillLead(nSpills) + out.NextStep
		}
		if s.Purpose == campaign.PurposeScore && (resultVerdict(s) == "REGRESSION" || resultVerdict(s) == "REGRESSION_VS_PARENT") &&
			out.NextState != nil && len(out.NextState.ComplementaryWinCases) > 0 && out.NextState.SynthesisHeadroomPct >= 1.5 {
			out.NextStep = fmt.Sprintf(
				"Complementary specialist: lost overall geomean to %s, but beat best on case(s) %v (>=5%% faster, ledger synthesis headroom +%.1f%%). Merge the fast branch directly or run campaign_sweep(mode=\"synthesize\", promote=true) to combine specialists.",
				out.NextState.ParentID, out.NextState.ComplementaryWinCases, out.NextState.SynthesisHeadroomPct,
			)
		} else if !budget.Exhausted && len(slowerStreak) >= 3 && verify.IsSlowerVerdict(verdict) {
			parent := s.ParentID
			if out.NextState != nil && out.NextState.ParentID != "" {
				parent = out.NextState.ParentID
			}
			if parent == "" {
				parent = "root"
			}
			out.NextStep = fmt.Sprintf(
				"STALL (%d consecutive slower submissions: %s). Stop retuning BLOCK/warps/knobs on this layout: call campaign_restore_parent(path=<file>, parent=%q) and switch parallelization axis, loop reduction structure, or kernel split/fusion decomposition.",
				len(slowerStreak), strings.Join(slowerStreak, ", "), parent,
			)
		} else if s.Purpose == campaign.PurposeScore && resultVerdict(s) == "GAIN" && !budget.Exhausted && out.NextState != nil {
			out.NextStep = fmt.Sprintf("New best parent=%s (+%.1f%% vs baseline). Edit your workspace copy and call campaign_submit(parent=%q, purpose=\"quick\", auto_promote=true) — no campaign_next call needed.", out.NextState.ParentID, out.NextState.BestGainPct, out.NextState.ParentID)
			if hasSpill {
				out.NextStep = spillLead(nSpills) + out.NextStep
			}
		} else if !budget.Exhausted && out.NextState != nil && out.NextState.ArchivePivot != nil {
			msg := fmt.Sprintf("Stagnation detected (%d barren turns). Pivot to older archive parent=%s (%s)", out.NextState.ArchivePivot.TrailingBarren, out.NextState.ArchivePivot.ParentID, out.NextState.ArchivePivot.Why)
			if len(out.NextState.ArchivePivot.WinCases) > 0 {
				msg += " or run campaign_sweep to synthesize specialists."
			} else {
				msg += "."
			}
			out.NextStep = msg
		}
		if verdict != "" && verdict != "GAIN" && verdict != "PASS_FASTER" && verdict != "ABLATION_TIMED" && verdict != "CONFIRMED" {
			evicted, _ := kb.LoadRatchetFilter(store.RSIDir(filepath.Dir(o.Dir)))
			out.RelatedEpisodes = matchRelatedEpisodes(
				o.spec.Optimize.MemoryRoot,
				campaignArchName(o.spec.Optimize),
				holdoutTask(o.spec.Optimize),
				s.ID,
				s.Family,
				diag,
				evicted,
				2,
			)
		}
		hasVendorProf := o.hasPassingVendorProfiler(ctx)
		out.hints = buildSubmissionHintsWithContext(o, s, budget, out.RelatedEpisodes, allSubs, hasVendorProf)
		if wb := extractWhiteboxMicroFeedback(s); wb != "" && !budget.Exhausted {
			out.NextStep = wb + " Fix the violated invariant in one minimal edit and resubmit via campaign_submit."
			out.hints = append([]string{wb}, out.hints...)
		}
		if len(allSubs) > 0 {
			maxRepairs := activeHintPolicyForRoot(filepath.Dir(o.Dir)).MaxFailedRepairs
			if maxRepairs <= 0 {
				maxRepairs = 3
			}
			rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(
				allSubs,
				adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
				maxRepairs,
			)
			parent := s.ParentID
			if parent == "" {
				parent = "root"
			}
			if out.NextState != nil && out.NextState.ParentID != "" {
				parent = out.NextState.ParentID
			}
			if rHints := throttleSubmitRubricHints(o.Dir, o.workFile, parent, rubs); len(rHints) > 0 {
				out.hints = tools.ClampHints(append(rHints, out.hints...))
			}
		}
		if out.NextState != nil && len(out.NextState.ComplementaryWinCases) > 0 && out.NextState.SynthesisHeadroomPct >= 1.5 {
			synthHint := fmt.Sprintf(
				"Submission %s beat current best on case(s) %v (+%.1f%% zero-remeasurement synthesis headroom across ledger specialists). Harvest complementary gains on demand: campaign_sweep(mode=\"synthesize\", promote=true)",
				s.ID, out.NextState.ComplementaryWinCases, out.NextState.SynthesisHeadroomPct,
			)
			out.hints = tools.ClampHints(append([]string{synthHint}, out.hints...))
		}
		dedupSubmissionWireProfile(&out, false)
	}
	if s.Terminal() {
		verdict := resultVerdict(s)
		if s.State == store.SubmissionInfra || s.State == store.SubmissionVoid || (verdict != "" && verdict != "PASS_FASTER" && verdict != "GAIN" && verdict != "ABLATION_TIMED") {
			restoreHint := "Draft preserved in place for quick refinement; to pivot directions from a clean parent, call campaign_restore_parent(path=<file>, parent=\"best\")."
			out.hints = tools.ClampHints(append(out.hints, restoreHint))
		}
		if ask := o.observeSubmission(ctx, s); ask != "" {
			out.hints = tools.ClampHints(append([]string{ask}, out.hints...))
		}
		if doneSpillCheck && doneSpillHint != "" {
			// Guarantee spill elimination stays pinned inside the 3-hint cap (behind only quick-promote).
			var pinned, rest []string
			for _, h := range out.hints {
				if h == doneSpillHint {
					continue
				}
				if s.Purpose == campaign.PurposeQuick && resultVerdict(s) == "PASS_FASTER" && strings.Contains(h, `purpose="score"`) {
					pinned = append(pinned, h)
					continue
				}
				rest = append(rest, h)
			}
			pinned = append(pinned, doneSpillHint)
			out.hints = tools.ClampHints(append(pinned, rest...))
		}
		if budget.TooLateToScore && !budget.Exhausted {
			if b, rerr := o.scoreReserve(ctx); rerr == nil {
				o.markTooLate(&out, b)
			}
		}
	}
	return out, err
}

// failedCheck says that the judge ran the kernel and its results were wrong. A score names this INCORRECT, and a
// quick test may have only the stage.
func failedCheck(s store.Submission) bool {
	var res struct {
		Verdict    string `json:"verdict"`
		ErrorStage string `json:"error_stage"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &res)
	return verify.CanonicalVerdict(res.Verdict, res.ErrorStage) == "INCORRECT"
}

func resultVerdict(s store.Submission) string {
	var res struct {
		Verdict string `json:"verdict"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &res)
	return res.Verdict
}

func inferBackendFilters(arch, controlPath string) (prefer []string, exclude []string) {
	isPy := strings.EqualFold(filepath.Ext(controlPath), ".py")
	if isPy {
		prefer = append(prefer, "triton")
	}
	switch verify.InferBackendFromArch(arch) {
	case "rocm":
		prefer = append(prefer, "rocm", "generic")
		exclude = []string{"maca", "cuda"}
	case "maca":
		prefer = append(prefer, "maca", "generic")
		exclude = []string{"cuda", "rocm", "rdna3"}
	case "cuda":
		prefer = append(prefer, "cuda", "generic")
		exclude = []string{"maca", "rocm", "rdna3"}
	default:
		prefer = append(prefer, "generic")
	}
	return prefer, exclude
}

// ClassifySubmissionBottleneck maps a submission result JSON to the prioritized
// physical bottleneck label, effective roofline percentage, and saturated buckets.
func ClassifySubmissionBottleneck(resultJSON string) (bound string, roofPct float64, saturated []string) {
	if strings.TrimSpace(resultJSON) == "" || resultJSON == "{}" {
		return "", 0, nil
	}
	var doc struct {
		NSpills             int     `json:"n_spills"`
		NRegs               int     `json:"n_regs"`
		OccupancyCliff      string  `json:"occupancy_cliff"`
		Profile             string  `json:"profile"`
		GPUEventUs          float64 `json:"gpu_event_us"`
		PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
		LaunchBound         bool    `json:"launch_bound"`
		Buckets             []struct {
			Bucket              string  `json:"bucket"`
			SpeedupVsRoot       float64 `json:"speedup_vs_root"`
			PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
		} `json:"buckets"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil {
		return "", 0, nil
	}
	roofPct = round3(doc.PhysicalRooflinePct)
	minSpd, maxSpd := math.MaxFloat64, 0.0
	var bucketPhysSum float64
	var bucketPhysCnt int
	for _, b := range doc.Buckets {
		if b.PhysicalRooflinePct > 0 {
			bucketPhysSum += b.PhysicalRooflinePct
			bucketPhysCnt++
		}
		if b.PhysicalRooflinePct >= 75.0 && b.Bucket != "" {
			saturated = append(saturated, fmt.Sprintf("%s(%.0f%%)", b.Bucket, b.PhysicalRooflinePct))
		}
		if b.SpeedupVsRoot > 0 {
			if b.SpeedupVsRoot < minSpd {
				minSpd = b.SpeedupVsRoot
			}
			if b.SpeedupVsRoot > maxSpd {
				maxSpd = b.SpeedupVsRoot
			}
		}
	}
	if roofPct <= 0 && bucketPhysCnt > 0 {
		roofPct = round3(bucketPhysSum / float64(bucketPhysCnt))
	}
	cliffLow := strings.ToLower(doc.OccupancyCliff)
	lowOccCliff := doc.NRegs >= 168 || strings.Contains(cliffLow, "low occupancy cliff") || strings.Contains(cliffLow, "1 cta/cu")
	switch {
	case doc.NSpills > 0 || strings.Contains(doc.Profile, "bound=REGISTER_OR_SRAM_SPILL"):
		bound = "REGISTER_OR_SRAM_SPILL"
	case doc.LaunchBound || (doc.GPUEventUs > 0 && doc.GPUEventUs < 15.0):
		bound = "LAUNCH_OVERHEAD_BOUND"
	case roofPct >= 75.0:
		bound = "ROOFLINE_SATURATED"
	case roofPct < 55.0 && lowOccCliff:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	case len(doc.Buckets) >= 2 && minSpd > 0 && maxSpd/minSpd >= 2.2 && roofPct >= 20.0:
		bound = "VARLEN_TAIL_IMBALANCE"
	case roofPct >= 45.0:
		bound = "MEM_BANDWIDTH_BOUND"
	case doc.GPUEventUs > 0 && roofPct > 0 && roofPct < 20.0:
		bound = "LOW_OCCUPANCY_UNDERUTILIZED"
	}
	return bound, roofPct, saturated
}

func (o *openCampaign) computeInlineNextState(ctx context.Context, current store.Submission) *SubmissionNextState {
	var allSubs []store.Submission
	if subs, serr := o.DB.ListSubmissions(ctx, o.ID, ""); serr == nil {
		allSubs = subs
	}
	trailingBarren := computeTrailingBarren(allSubs)
	minPivotTurns := 2
	if pol := activeHintPolicyForRoot(filepath.Dir(o.Dir)); pol.StagnationPivotTurns > 0 {
		minPivotTurns = pol.StagnationPivotTurns
	}

	arch, err := loadLedgerSanitizedArchive(ctx, o)
	if err != nil || arch == nil {
		return &SubmissionNextState{
			ParentID:          "root",
			ParentPath:        o.baseline,
			ResidualDiagnosis: buildOnlineResidualDiagnosis(allSubs, false, trailingBarren, minPivotTurns),
		}
	}
	ns := &SubmissionNextState{
		ParentID:   "root",
		ParentPath: o.baseline,
	}
	ns.DominantBound, ns.PhysicalRooflinePct, ns.SaturatedBuckets = ClassifySubmissionBottleneck(current.ResultJSON)
	root := arch.byID["root"]
	best := arch.Best()
	if best != nil && best.ID != "" && best.ID != "root" {
		ns.ParentID = best.ID
		if best.SourcePath != "" {
			ns.ParentPath = best.SourcePath
		}
		ns.BestID = best.ID
		ns.BestGainPct = round3(best.SpeedupPct)
	}
	cases := o.spec.Optimize.Cases
	if len(cases) > 1 && root != nil && best != nil && best.ID != "root" && len(best.CaseLatenciesUs) > 0 {
		type cSpd struct {
			cid int
			spd float64
		}
		var spds []cSpd
		for _, cid := range cases {
			bu, cu := root.CaseLatenciesUs[cid], best.CaseLatenciesUs[cid]
			if bu > 0 && cu > 0 {
				spds = append(spds, cSpd{cid: cid, spd: bu / cu})
			}
		}
		slices.SortFunc(spds, func(a, b cSpd) int {
			if a.spd < b.spd {
				return -1
			}
			if a.spd > b.spd {
				return 1
			}
			return a.cid - b.cid
		})
		for i := 0; i < min(4, len(spds)); i++ {
			ns.LaggingCases = append(ns.LaggingCases, spds[i].cid)
		}
	}

	// Check complementary per-shape wins and zero-remeasurement ledger synthesis headroom across valid scored nodes.
	if len(cases) >= 2 && root != nil && best != nil && len(best.CaseLatenciesUs) > 0 {
		curLats := extractSubmissionCaseLatencies(current.ResultJSON, cases)
		if current.Purpose == campaign.PurposeScore && len(curLats) == len(cases) &&
			(resultVerdict(current) == "REGRESSION" || resultVerdict(current) == "REGRESSION_VS_PARENT") &&
			isCorrectMixedScoreResult(current.ResultJSON, len(cases)) {
			for _, cid := range cases {
				bu := best.CaseLatenciesUs[cid]
				if bu > 0 && curLats[cid] > 0 && curLats[cid] <= bu*0.95 {
					ns.ComplementaryWinCases = append(ns.ComplementaryWinCases, cid)
				}
			}
		}
		oracleBest := make(map[int]float64, len(cases))
		for _, cid := range cases {
			if u := best.CaseLatenciesUs[cid]; u > 0 {
				oracleBest[cid] = u
			}
		}
		if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
			for _, sub := range subs {
				if sub.Purpose != campaign.PurposeScore || sub.ZeroGPUT0 {
					continue
				}
				v := resultVerdict(sub)
				if v != "GAIN" && v != "REGRESSION_VS_PARENT" && !(v == "REGRESSION" && isCorrectMixedScoreResult(sub.ResultJSON, len(cases))) {
					continue
				}
				cl := extractSubmissionCaseLatencies(sub.ResultJSON, cases)
				if len(cl) != len(cases) {
					continue
				}
				for _, cid := range cases {
					if u := cl[cid]; u > 0 && (oracleBest[cid] <= 0 || u < oracleBest[cid]) {
						oracleBest[cid] = u
					}
				}
			}
		}
		var champLog, oracleLog float64
		complete := true
		for _, cid := range cases {
			ru := root.CaseLatenciesUs[cid]
			cu := best.CaseLatenciesUs[cid]
			ou := oracleBest[cid]
			if ru <= 0 || cu <= 0 || ou <= 0 {
				complete = false
				break
			}
			champLog += math.Log(ru / cu)
			oracleLog += math.Log(ru / ou)
		}
		if complete {
			champGeo := math.Exp(champLog / float64(len(cases)))
			oracleGeo := math.Exp(oracleLog / float64(len(cases)))
			if champGeo > 0 && oracleGeo > champGeo*1.005 {
				ns.SynthesisHeadroomPct = round3(100.0 * (oracleGeo/champGeo - 1.0))
			}
		}
	}
	ns.ArchivePivot = selectHeterogeneousArchivePivot(arch, cases, trailingBarren, minPivotTurns)
	ns.ResidualDiagnosis = buildOnlineResidualDiagnosis(allSubs, best != nil && best.ID != "root", trailingBarren, minPivotTurns)
	ns.HotspotProfile, ns.ProfileTier = o.resolveActiveHotspotProfile(allSubs, current, best)

	return ns
}

func extractProfileTierBadge(prof string) string {
	if idx := strings.Index(prof, "tier="); idx >= 0 {
		rest := prof[idx+len("tier="):]
		for i, r := range rest {
			if r == ' ' || r == ']' || r == '\n' || r == ';' {
				return rest[:i]
			}
		}
		return rest
	}
	firstLine := prof
	if nl := strings.IndexByte(prof, '\n'); nl >= 0 {
		firstLine = prof[:nl]
	}
	if lb := strings.IndexByte(firstLine, '['); lb >= 0 {
		if rb := strings.IndexByte(firstLine[lb:], ']'); rb > 1 {
			b := strings.ToLower(firstLine[lb+1 : lb+rb])
			switch {
			case strings.Contains(b, "ncu") || strings.Contains(b, "mcprofiler"):
				return "hardware_pmu"
			case strings.Contains(b, "nsys") || strings.Contains(b, "mctracer") || strings.Contains(b, "rocprofv3"):
				if strings.Contains(b, "+") {
					return "timeline_tracer+compiler_static"
				}
				return "timeline_tracer"
			default:
				return "compiler_static"
			}
		}
	}
	return ""
}

func (o *openCampaign) resolveActiveHotspotProfile(allSubs []store.Submission, current store.Submission, best *Candidate) (string, string) {
	if p := submissionProfileWithDir(o.Dir, current); p != "" && !strings.HasPrefix(p, "not available:") {
		return clipMiddle(p, 1200), extractProfileTierBadge(p)
	}
	if best != nil && best.ID != "" && best.ID != "root" {
		targetID := nonEmpty(prunedFrom(best.ID), best.ID)
		for i := len(allSubs) - 1; i >= 0; i-- {
			if allSubs[i].ID == targetID {
				if p := submissionProfileWithDir(o.Dir, allSubs[i]); p != "" && !strings.HasPrefix(p, "not available:") {
					return clipMiddle(p, 1200), extractProfileTierBadge(p)
				}
				break
			}
		}
	}
	if b, err := os.ReadFile(filepath.Join(o.Dir, "eval", "baseline-profile.txt")); err == nil {
		p := strings.TrimSpace(string(b))
		if p != "" {
			return clipMiddle(p, 1200), extractProfileTierBadge(p)
		}
	}
	return "", ""
}

func mixedEffectNextStep(s store.Submission) string {
	var doc struct {
		GainPct float64 `json:"gain_vs_baseline_pct"`
		Cases   []struct {
			Case    int    `json:"case"`
			Verdict string `json:"verdict"`
		} `json:"cases"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &doc) != nil || doc.GainPct <= 1.0 || len(doc.Cases) < 2 {
		return ""
	}
	var wins, regs []int
	for _, c := range doc.Cases {
		switch verify.CanonicalVerdict(c.Verdict, "") {
		case "GAIN":
			wins = append(wins, c.Case)
		case "REGRESSION", "NOISY":
			regs = append(regs, c.Case)
		case "INCORRECT", "CHECK_MEASUREMENT":
			return ""
		}
	}
	if len(wins) == 0 || len(regs) == 0 {
		return ""
	}
	return fmt.Sprintf("Mixed-effect specialist (+%.1f%% overall geomean, %d/%d shapes GAIN) blocked ONLY by case(s) %v: keep the fast kernel intact for winning shapes and dispatch a shape-specialized tile/kernel branch specifically for case(s) %v (or run campaign_sweep mode=synthesize once another specialist covers %v).",
		doc.GainPct, len(wins), len(doc.Cases), regs, regs, regs)
}

type submitInternalOpts struct {
	quotaExempt           bool
	exemptReason          string
	constituentParents    []store.ConstituentParent
	workspacePath         string
	skipWorkspaceRegister bool
	expectedSourceSHA     string
}

// Submit queues one source file from an external caller (never quota-exempt).
func (s *CampaignService) Submit(ctx context.Context, a tools.CampaignSubmitArgs) (any, error) {
	return s.submitWithOpts(ctx, a, submitInternalOpts{})
}

func (s *CampaignService) submitWithOpts(ctx context.Context, a tools.CampaignSubmitArgs, iopts submitInternalOpts) (any, error) {
	internalQuotaExempt := iopts.quotaExempt
	o, closeDB, err := s.open(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	if err := o.Pump(ctx); err != nil {
		return nil, err
	}
	o.workFile = cmp.Or(iopts.workspacePath, a.Path)
	if a.Purpose == "" {
		a.Purpose = campaign.PurposeScore
	}
	switch a.Purpose {
	case campaign.PurposeScore:
		if len(a.Cases) > 0 {
			return nil, errors.New("score always runs every case; use purpose quick for a subset")
		}
	case campaign.PurposeQuick, campaign.PurposeAblate:
		for _, c := range a.Cases {
			if !slices.Contains(o.spec.Optimize.Cases, c) {
				return nil, fmt.Errorf("case %d is not part of this campaign; its cases are %v", c, o.spec.Optimize.Cases)
			}
		}
		if a.Purpose == campaign.PurposeQuick && s.WorkerID != "" && !internalQuotaExempt {
			if sh, m, ok := ShardForWorker(o.Dir, s.WorkerID); ok {
				scoped, serr := ScopeShardedQuickCases(sh, m, a.Purpose, a.Cases)
				if serr != nil {
					return nil, serr
				}
				a.Cases = scoped
			}
		}
	default:
		return nil, fmt.Errorf("purpose %q must be quick, score or ablate", a.Purpose)
	}
	if b := strings.ToLower(strings.TrimSpace(a.ProfilerBackend)); b != "" && !slices.Contains(tools.ProfilerBackends, b) {
		return nil, fmt.Errorf("profiler_backend %q must be one of %v", a.ProfilerBackend, tools.ProfilerBackends)
	}
	if a.Path == "" || a.Parent == "" {
		return nil, errors.New("path and parent are required; parent is a candidate ID, or \"root\" for the baseline")
	}
	if got, want := filepath.Ext(a.Path), filepath.Ext(o.baseline); got != want {
		return nil, fmt.Errorf("the source must be a %q file like the baseline, not %q", want, got)
	}
	arch, err := loadLedgerSanitizedArchive(ctx, o)
	if err != nil {
		return nil, fmt.Errorf("campaign state is unreadable: %w", err)
	}
	parentID, parentPath, err := findParent(arch, o.baseline, a.Parent)
	if err != nil && a.Purpose == campaign.PurposeQuick && len(a.Edits) == 0 && strings.TrimSpace(a.Patch) == "" {
		// When screening a standalone workspace file in quick mode, if the agent cited an unscored quick
		// submission ID (e.g. s0001) instead of its scored parent, walk back to that quick submission's scored parent.
		if sub, serr := o.DB.GetSubmission(ctx, strings.TrimSpace(a.Parent)); serr == nil && sub.CampaignID == o.ID && sub.Purpose == campaign.PurposeQuick && sub.ParentID != "" {
			if pid, ppath, perr := findParent(arch, o.baseline, sub.ParentID); perr == nil {
				parentID, parentPath, err = pid, ppath, nil
			}
		}
	}
	if err != nil {
		return nil, err
	}
	parentSrc, err := os.ReadFile(parentPath)
	if err != nil {
		return nil, err
	}
	submitPath := a.Path
	if a.Purpose == campaign.PurposeAblate && (len(a.Edits) > 0 || strings.TrimSpace(a.Patch) != "") {
		// Apply inline ablation edits to a scratch draft so workspace kernel.py stays clean for later sweeps/submits.
		draftDir := filepath.Join(o.Dir, "eval", "tool-drafts")
		if mkErr := os.MkdirAll(draftDir, 0o755); mkErr != nil {
			return nil, mkErr
		}
		ext := filepath.Ext(a.Path)
		if ext == "" {
			ext = filepath.Ext(parentPath)
		}
		submitPath = filepath.Join(draftDir, fmt.Sprintf("ablate-%d%s", time.Now().UTC().UnixNano(), ext))
	}
	if submitPath == a.Path && (len(a.Edits) > 0 || strings.TrimSpace(a.Patch) != "") {
		if werr := s.refuseSealedWrite(ctx, o, submitPath); werr != nil {
			return nil, fmt.Errorf("%w; pass your working file as path and keep parent=%q", werr, a.Parent)
		}
	}
	fusedCount, fusedFrom, parsedMethod, parsedHyp, economyHint, fuseErr := applyFusedSubmitEdits(submitPath, parentID, parentPath, string(parentSrc), a.Edits, a.Patch, o.baseline, o.spec.Optimize.ControlPath)
	if fuseErr != nil {
		return nil, fuseErr
	}
	if a.Family == "" && parsedMethod != "" {
		a.Family = parsedMethod
	}
	if a.Hypothesis == "" && parsedHyp != "" {
		a.Hypothesis = parsedHyp
	}
	parentSHA := hashContent(string(parentSrc))
	if a.Purpose != campaign.PurposeAblate && fusedFrom != "parent" {
		if wsEvents, werr := o.DB.ListWorkspaceEvents(ctx, o.ID); werr == nil && len(wsEvents) > 0 {
			absTarget, _ := filepath.Abs(submitPath)
			for idx := len(wsEvents) - 1; idx >= 0; idx-- {
				ev := wsEvents[idx]
				if ev.TargetPath == absTarget || ev.TargetPath == submitPath {
					if ev.RestoredParentID != "" && ev.RestoredParentID != parentID && !isAncestorInArchive(arch, ev.RestoredParentID, parentID) {
						_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
							CampaignID: o.ID,
							Source:     store.FrictionEngine,
							Kind:       "ambiguous-instruction",
							Signature:  "lineage:parent_mismatch_after_restore",
							Tool:       "campaign_submit",
							Text:       fmt.Sprintf("workspace %s was last restored to %s, but submission declared parent=%s", filepath.Base(submitPath), ev.RestoredParentID, parentID),
							Evidence:   fmt.Sprintf("restored=%s(%s) declared=%s(%s)", ev.RestoredParentID, ev.RestoredSHA256[:min(8, len(ev.RestoredSHA256))], parentID, parentSHA[:min(8, len(parentSHA))]),
						})
					}
					break
				}
			}
		}
	}
	hasUserFriction := strings.TrimSpace(a.Friction) != ""
	candBytes, rerr := os.ReadFile(submitPath)
	if rerr != nil {
		return nil, fmt.Errorf("read candidate source %s: %w", submitPath, rerr)
	}
	candSHA := hashContent(string(candBytes))
	wantsProfile := a.Profile || len(a.ProfileCases) > 0 || strings.TrimSpace(a.ProfilerBackend) != ""
	if wantsProfile && !a.AutoPromote && !internalQuotaExempt && len(candBytes) > 0 {
		if subs, serr := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone); serr == nil {
			for idx := len(subs) - 1; idx >= 0; idx-- {
				prev := subs[idx]
				if prev.SourceSHA256 != candSHA || prev.Purpose != a.Purpose || prev.ParentID != parentID ||
					!sameRequestedCases(prev.CasesJSON, a.Cases) || !submissionPassedCorrectness(prev) {
					continue
				}
				alreadyProfiled := submissionProfileWithDir(o.Dir, prev) != "" &&
					!strings.HasPrefix(submissionProfileWithDir(o.Dir, prev), "not available:")
				if !alreadyProfiled || len(a.ProfileCases) > 0 || strings.TrimSpace(a.ProfilerBackend) != "" {
					created := false
					out, err := o.reply(ctx, prev)
					out.Created = &created
					out.FusedEdits = fusedCount
					s.captureHotspotIfNeeded(ctx, o, prev, true, a.ProfileCases, a.ProfilerBackend, &out)
					s.finalizeSubmissionReply(ctx, o, prev, submitPath, &out)
					return out, err
				}
				break
			}
		}
	}
	if iopts.expectedSourceSHA != "" && candSHA != iopts.expectedSourceSHA {
		return nil, fmt.Errorf("auto-promote source SHA mismatch: got %s, want %s", candSHA, iopts.expectedSourceSHA)
	}
	if stuckRep, blocked := s.checkStuckBreaker(ctx, o, a.Purpose, submitPath, candBytes, parentID, parentSHA, string(parentSrc), a.Family, a.Cases, hasUserFriction, internalQuotaExempt); blocked {
		if strings.TrimSpace(a.Friction) != "" {
			_, _, _ = o.DB.RecordFriction(ctx, agentFriction(o.ID, tools.CampaignFrictionArgs{
				Kind: "other", Text: a.Friction, Submission: stuckRep.ID, Evidence: "reported with campaign_submit of " + filepath.Base(submitPath),
			}))
		}
		recordAndCollectTeamDelta(o.Dir, s.WorkerID, submitPath, store.Submission{}, s.activeHintPolicy(), stuckRep)
		return *stuckRep, nil
	}
	s.deliverSettlements(ctx, o) // what an interrupted settlement has scored must not reach this submission too
	contextRefs, cerr := contextRefsForSubmission(ctx, o.Dir, s.WorkerID, candSHA, a.EvidenceRefs)
	if cerr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", cerr)
	}
	gateSig := activeGateSignature(o)
	if !internalQuotaExempt && a.Purpose == campaign.PurposeQuick && a.AutoPromote && len(a.Cases) == 0 {
		if tailNote, ok := o.shouldUpgradeTailQuickToDirectScore(ctx); ok {
			a.Purpose = campaign.PurposeScore
			a.AutoPromote = false
			iopts.exemptReason = store.ExemptAutoPromoteQuick
			if economyHint != "" {
				economyHint = tailNote + "; " + economyHint
			} else {
				economyHint = tailNote
			}
		}
	}
	if !strings.Contains(gateSig, ":guardrail:") {
		subs, serr := o.DB.ListSubmissions(ctx, o.ID, "")
		if serr == nil && candSHA != "" {
			curFloor := activeFloorPct(o)
			needsWake := false
			for _, prev := range subs {
				if prev.SourceSHA256 == candSHA && prev.Purpose == a.Purpose && eligibleForGateRetest(prev, gateSig, curFloor) {
					needsWake = true
					break
				}
			}
			if !needsWake {
				gateSig = ""
			}
		}
	}
	if err := o.checkScoreReserveGate(ctx, a.Purpose, candSHA, parentSHA, a.Cases, gateSig, iopts); err != nil {
		return nil, err
	}
	const maxQueuedExplorePerWorker = 2
	if s.WorkerID != "" && !internalQuotaExempt && (a.Purpose == campaign.PurposeQuick || a.Purpose == campaign.PurposeAblate) {
		dedupKey, _, kerr := campaign.SubmissionDedupKey(a.Purpose, candSHA, parentSHA, a.Cases, gateSig)
		if kerr != nil {
			return nil, kerr
		}
		reusable, rerr := o.DB.HasReusableSubmission(ctx, o.ID, dedupKey)
		if rerr != nil {
			return nil, rerr
		}
		if !reusable {
			subs, serr := o.DB.ListSubmissions(ctx, o.ID, "")
			if serr != nil {
				return nil, serr
			}
			if openCnt, oldestID := countWorkerOpenExplorations(o.Dir, s.WorkerID, subs); openCnt >= maxQueuedExplorePerWorker {
				return nil, fmt.Errorf("worker %s already has %d in-flight exploration submission(s) (limit %d); await via campaign_result(submission=%q) or submit a decision-tier score", s.WorkerID, openCnt, maxQueuedExplorePerWorker, oldestID)
			}
		}
	}
	sub, created, err := o.Submit(ctx, campaign.SubmitRequest{
		Path: submitPath, SourceBytes: candBytes, SourceExt: filepath.Ext(submitPath), Purpose: a.Purpose, ParentID: parentID, ParentSHA: parentSHA,
		Family: a.Family, Hypothesis: a.Hypothesis, EvidenceRefs: appendRefs(nil, a.EvidenceRefs...),
		ConstituentParents: iopts.constituentParents, InjectedContext: contextRefs,
		Cases: a.Cases, QuotaExempt: internalQuotaExempt, ExemptReason: iopts.exemptReason, GateSignature: gateSig,
	})
	if strings.TrimSpace(a.Friction) != "" {
		// A refused submission has no ID, but its report still counts.
		if _, _, ferr := o.DB.RecordFriction(ctx, agentFriction(o.ID, tools.CampaignFrictionArgs{
			Kind: "other", Text: a.Friction, Submission: sub.ID, Evidence: "reported with campaign_submit of " + filepath.Base(submitPath),
		})); ferr != nil {
			fmt.Fprintf(os.Stderr, "campaign %s: the friction report was not kept: %v\n", o.ID, ferr)
		}
	}
	if err != nil {
		return nil, err
	}
	wsPath := cmp.Or(iopts.workspacePath, a.Path)
	if (a.Purpose != campaign.PurposeAblate && !iopts.skipWorkspaceRegister) || created {
		intentPath := wsPath
		if iopts.skipWorkspaceRegister {
			intentPath = ""
		}
		registerSubmissionIntent(o.Dir, s.WorkerID, intentPath, sub, created)
	}
	if !sub.Terminal() {
		var waitDur time.Duration
		switch {
		case a.WaitSeconds != nil:
			waitDur = s.wait(a.WaitSeconds)
		case a.Purpose == campaign.PurposeQuick || a.Purpose == campaign.PurposeAblate:
			if a.AutoPromote || wantsProfile {
				waitDur = s.wait(nil)
			} else {
				waitDur = min(s.fastWait(), s.wait(nil))
			}
		}
		if waitDur > 0 {
			if waited, werr := o.Wait(ctx, sub.ID, waitDur); werr == nil {
				sub = waited
			}
		}
	}
	var autoPromoteErr string
	if a.AutoPromote && a.Purpose == campaign.PurposeQuick && sub.State == store.SubmissionDone && quickEligibleForAutoPromote(sub) {
		// Persist tentative quick attribution BEFORE promoting so asynchronous/timed-out score runs never drop it.
		s.settleSubmissionAttribution(ctx, o, sub)
		scoreArgs := a
		scoreArgs.Path = o.SourcePath(sub.SourceSHA256, sub.SourceExt)
		scoreArgs.Parent = parentID
		scoreArgs.Purpose = campaign.PurposeScore
		scoreArgs.Cases = nil
		scoreArgs.AutoPromote = false
		scoreArgs.Edits = nil
		scoreArgs.Patch = ""
		if scoreArgs.WaitSeconds == nil {
			maxSec := int(s.wait(nil) / time.Second)
			scoreArgs.WaitSeconds = &maxSec
		}
		promoted, perr := s.submitWithOpts(ctx, scoreArgs, submitInternalOpts{
			exemptReason:          store.ExemptAutoPromoteQuick,
			workspacePath:         wsPath,
			skipWorkspaceRegister: iopts.skipWorkspaceRegister,
			expectedSourceSHA:     sub.SourceSHA256,
		})
		if perr != nil {
			autoPromoteErr = perr.Error()
			if !errors.Is(perr, store.ErrBudgetExhausted) {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "submit:auto_promote_failed", perr)
			}
		} else if prep, ok := promoted.(SubmissionReply); ok {
			prep.AutoPromotedFrom = sub.ID
			prep.FusedEdits = fusedCount
			prep.FusedAppliedFrom = fusedFrom
			if economyHint != "" {
				prep.PatchEconomy = economyHint
				prep.hints = tools.ClampHints(append([]string{economyHint}, prep.hints...))
			}
			return prep, nil
		}
	}
	out, err := o.reply(ctx, sub)
	out.Created = &created
	out.FusedEdits = fusedCount
	out.FusedAppliedFrom = fusedFrom
	if autoPromoteErr != "" {
		out.AutoPromoteError = autoPromoteErr
		msg := "auto_promote skipped/failed: " + autoPromoteErr
		out.NextStep = msg + ". " + out.NextStep
		out.hints = tools.ClampHints(append([]string{msg}, out.hints...))
	}
	if economyHint != "" {
		out.PatchEconomy = economyHint
		out.hints = tools.ClampHints(append([]string{economyHint}, out.hints...))
	}
	if wantsProfile {
		if werr := writePendingProfileRequest(o.Dir, sub.ID, a.ProfileCases, a.ProfilerBackend); werr != nil && o.DB != nil {
			_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
				CampaignID: o.ID,
				Source:     store.FrictionEngine,
				Kind:       "tool-failure",
				Tool:       "campaign_submit",
				Signature:  "infra:profile-cache-write",
				Text:       werr.Error(),
			})
		}
	}
	s.finalizeSubmissionReply(ctx, o, sub, wsPath, &out)
	return out, err
}

func sameRequestedCases(prevCasesJSON string, reqCases []int) bool {
	var prev []int
	_ = json.Unmarshal([]byte(prevCasesJSON), &prev)
	norm := func(in []int) []int {
		if len(in) == 0 {
			return nil
		}
		cp := append([]int(nil), in...)
		slices.Sort(cp)
		return slices.Compact(cp)
	}
	return slices.Equal(norm(prev), norm(reqCases))
}

func pendingProfileRequestPath(campaignDir, subID string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(subID) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", "pending-"+subID+".txt")
}

func writePendingProfileRequest(campaignDir, subID string, cases []int, backend string) error {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return nil
	}
	var cs []string
	for _, c := range cases {
		cs = append(cs, strconv.Itoa(c))
	}
	return proc.WriteFileAtomic(p, []byte(strings.TrimSpace(backend)+"\n"+strings.Join(cs, ",")+"\n"), 0o644)
}

func consumePendingProfileRequest(campaignDir, subID string) (ok bool, cases []int, backend string) {
	p := pendingProfileRequestPath(campaignDir, subID)
	if p == "" {
		return false, nil, ""
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return false, nil, ""
	}
	_ = os.Remove(p)
	lines := strings.Split(string(b), "\n")
	if len(lines) > 0 {
		backend = strings.TrimSpace(lines[0])
	}
	if len(lines) > 1 {
		for _, tok := range strings.Split(strings.TrimSpace(lines[1]), ",") {
			if cid, perr := strconv.Atoi(strings.TrimSpace(tok)); perr == nil {
				cases = append(cases, cid)
			}
		}
	}
	return true, cases, backend
}

func submissionPassedCorrectness(s store.Submission) bool {
	if s.ZeroGPUT0 || s.State != store.SubmissionDone {
		return false
	}
	verdict, stage, _ := parseSubmissionDiag(s)
	switch stage {
	case "T0", "T1_MICRO", "lint", "lock", "compile", "check", "corner_check", "T1", "oracle", "post_bench_replay", "sanitizer", "stateful_integrity":
		return false
	}
	if verify.IsBrokenSource(verdict, stage) {
		return false
	}
	switch verify.CanonicalVerdict(verdict, stage) {
	case "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST", "UNCHANGED_BINARY", "EVALUATION_ERROR":
		return false
	}
	var qdoc struct {
		Passed             *bool `json:"passed"`
		CornerChecksPassed *bool `json:"corner_checks_passed"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &qdoc) == nil {
		if qdoc.Passed != nil && !*qdoc.Passed {
			return false
		}
		if qdoc.CornerChecksPassed != nil && !*qdoc.CornerChecksPassed {
			return false
		}
	}
	return true
}

// captureHotspotIfNeeded executes Point-3 profiling (explicit on-demand profile=true or automatic
// stagnation window hotspot capture) on the slowest/requested cases when no profile is stored yet.
func (s *CampaignService) captureHotspotIfNeeded(ctx context.Context, o *openCampaign, sub store.Submission, explicit bool, reqCases []int, backendOverride string, out *SubmissionReply) {
	if out == nil || !sub.Terminal() || !submissionPassedCorrectness(sub) {
		return
	}
	forceRefresh := explicit && (len(reqCases) > 0 || strings.TrimSpace(backendOverride) != "")
	if !forceRefresh {
		if existing := submissionProfileWithDir(o.Dir, sub); existing != "" && !strings.HasPrefix(existing, "not available:") {
			if out.NextState != nil {
				out.NextState.HotspotProfile = clipMiddle(existing, 1200)
				out.NextState.ProfileTier = extractProfileTierBadge(existing)
			}
			if explicit || out.NextState == nil {
				out.HotspotProfile = existing
			}
			return
		}
	}
	shouldCapture := explicit
	isStagnationPivot := false
	if o.DB != nil {
		if allSubs, err := o.DB.ListSubmissions(ctx, o.ID, ""); err == nil {
			tb := computeTrailingBarren(allSubs)
			pivot := max(2, s.activeHintPolicy().StagnationPivotTurns)
			if tb >= pivot && tb%pivot == 0 {
				isStagnationPivot = true
				if !shouldCapture {
					shouldCapture = true
				}
			}
		}
	}
	if !shouldCapture {
		return
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return
	}
	defer closeAll()
	if !r.canProfile() && !explicit {
		return
	}
	srcPath := o.SourcePath(sub.SourceSHA256, nonEmpty(sub.SourceExt, filepath.Ext(o.baseline)))
	if _, serr := os.Stat(srcPath); serr != nil {
		return
	}
	cases := reqCases
	if len(cases) == 0 {
		candLats := extractSubmissionCaseLatencies(sub.ResultJSON, r.cfg.Cases)
		if out.NextState != nil && len(out.NextState.LaggingCases) > 0 && len(candLats) == 0 {
			cases = out.NextState.LaggingCases[:min(2, len(out.NextState.LaggingCases))]
		} else {
			cases = r.selectHotspotCases(candLats)
		}
	}
	r.activeSubID = sub.ID
	reqBackend := strings.TrimSpace(backendOverride)
	if reqBackend == "" {
		reqBackend = strings.TrimSpace(r.cfg.ProfilerBackend)
	}
	platformHint := strings.TrimSpace(campaignArchName(r.cfg) + " " + r.cfg.Monitor)
	effBackend, gateNote := reqBackend, ""
	if explicit {
		if effBackend == "" {
			effBackend = "auto"
		}
	} else {
		effBackend, gateNote = gateAutoProfilerBackend(reqBackend, platformHint, sub, countPriorVendorProfiles(o.Dir), isStagnationPivot)
	}
	usedBackend, prof, reason := r.runProfile(ctx, srcPath, cases, effBackend)
	if strings.TrimSpace(prof) == "" {
		if explicit {
			// The agent asked for this profile. Without an answer it asks again, and so does the hint.
			out.HotspotProfile = clipMiddle("not available: "+nonEmpty(reason, "no profiler works for this adapter and device")+"; go on without profile=true", 400)
			if existing := submissionProfileWithDir(o.Dir, sub); existing == "" {
				if werr := writeCachedSourceProfile(o.Dir, sub.SourceSHA256, out.HotspotProfile); werr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "profile:cache_write_failed", werr)
				}
			}
			out.hints = slices.DeleteFunc(out.hints, func(h string) bool { return strings.Contains(h, "profile=true") })
		}
		return
	}
	if gateNote != "" {
		prof += "\n" + gateNote
	}
	formatted := prof
	if usedBackend != "" && usedBackend != "none" {
		formatted = "[" + usedBackend + "] " + prof
	}
	if werr := writeCachedSourceProfile(o.Dir, sub.SourceSHA256, formatted); werr != nil && o.DB != nil {
		_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
			CampaignID: o.ID,
			Source:     store.FrictionEngine,
			Kind:       "tool-failure",
			Tool:       "campaign_submit",
			Signature:  "infra:profile-cache-write",
			Text:       werr.Error(),
		})
	}
	out.HotspotProfile = clipMiddle(formatted, 1500)
	if out.NextState != nil && (explicit || out.HotspotProfile == "") {
		out.NextState.HotspotProfile = clipMiddle(formatted, 1200)
		out.NextState.ProfileTier = extractProfileTierBadge(formatted)
	} else if out.NextState != nil && out.NextState.ProfileTier == "" {
		out.NextState.ProfileTier = extractProfileTierBadge(formatted)
	}
}

func (o *openCampaign) hasPassingVendorProfiler(ctx context.Context) bool {
	if o == nil || o.DB == nil {
		return false
	}
	evs, err := o.DB.ListProbeEvents(ctx, "", 64)
	if err != nil {
		return false
	}
	for _, ev := range evs {
		if ev.CampaignID != "" && ev.CampaignID != o.ID {
			continue
		}
		if strings.HasPrefix(ev.ProbeID, "prof-") && strings.EqualFold(ev.Status, "pass") {
			return true
		}
	}
	return false
}

// dedupSubmissionWireProfile removes duplicate HotspotProfile copies from wire-only SubmissionReply
// when SubmissionView.Result already carries the canonical "profile" field (preserving the
// ScoreOutcome.Profile contract while eliminating 2x-3x redundant bytes). Explicit profile=true
// and stagnation captures still keep their top-level HotspotProfile field.
func dedupSubmissionWireProfile(out *SubmissionReply, keepExplicitHotspot bool) {
	if out == nil || len(out.Result) == 0 {
		return
	}
	var doc struct {
		Profile string `json:"profile"`
	}
	if json.Unmarshal(out.Result, &doc) != nil || strings.TrimSpace(doc.Profile) == "" || strings.HasPrefix(doc.Profile, "not available:") {
		return
	}
	if !keepExplicitHotspot {
		out.HotspotProfile = ""
		if out.NextState != nil && out.NextState.HotspotProfile != "" {
			if out.NextState.ProfileTier == "" {
				out.NextState.ProfileTier = extractProfileTierBadge(out.NextState.HotspotProfile)
			}
			// Only drop NextState.HotspotProfile when it mirrors the same submission's result.profile.
			resClip := clipMiddle(doc.Profile, 1200)
			if out.NextState.HotspotProfile == resClip || strings.HasPrefix(doc.Profile, out.NextState.HotspotProfile) || strings.HasPrefix(out.NextState.HotspotProfile, resClip[:min(len(resClip), 120)]) {
				out.NextState.HotspotProfile = ""
			}
		}
	}
}

func (s *CampaignService) finalizeSubmissionReply(ctx context.Context, o *openCampaign, sub store.Submission, candPath string, out *SubmissionReply) {
	if out == nil {
		return
	}
	if !sub.Terminal() || sub.State != store.SubmissionDone {
		// Still deliver peer [TeamIntent]/[TeamBest]/[TeamGuard] updates inline on async queued replies.
		if !sub.Terminal() {
			recordAndCollectTeamDelta(o.Dir, s.WorkerID, candPath, sub, s.activeHintPolicy(), out)
		}
		return
	}
	pendOK, pendCases, pendBackend := consumePendingProfileRequest(o.Dir, sub.ID)
	s.captureHotspotIfNeeded(ctx, o, sub, pendOK, pendCases, pendBackend, out)
	dedupSubmissionWireProfile(out, pendOK || out.HotspotProfile != "")
	if !submissionPassedCorrectness(sub) && !pendOK && out.NextState != nil {
		if out.NextState.ProfileTier == "" && out.NextState.HotspotProfile != "" {
			out.NextState.ProfileTier = extractProfileTierBadge(out.NextState.HotspotProfile)
		}
		out.NextState.HotspotProfile = ""
	}
	s.settleSubmissionAttribution(ctx, o, sub)
	s.injectBottleneckMicroCard(ctx, o, sub, out)
	pol := s.activeHintPolicy()
	if sub.ExemptReason != store.ExemptAutoBucketSynth {
		s.tryAutoSynthesizeShardedTeam(ctx, o, sub, out)
	}
	recordAndCollectTeamDelta(o.Dir, s.WorkerID, candPath, sub, pol, out)
	if o.DB != nil {
		if allSubs, err := o.DB.ListSubmissions(ctx, o.ID, ""); err == nil {
			rs := computeCampaignRouteState(o.ID, allSubs, sub, pol)
			if s.WorkerID != "" {
				if werr := gateway.WriteRouteStateFile(WorkerRouteStatePath(o.Dir, s.WorkerID), rs); werr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "gateway:write_worker_route_state_failed", werr)
				}
			}
			if werr := gateway.WriteRouteState(o.Dir, rs); werr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "gateway:write_route_state_failed", werr)
			}
			if out.NextState != nil {
				out.NextState.RoutedTier = rs.RecommendedTier
			}
		}
	}
}

func quickEligibleForAutoPromote(s store.Submission) bool {
	var res struct {
		Verdict        string  `json:"verdict"`
		AllCases       bool    `json:"all_cases"`
		ParentSpeedup  float64 `json:"parent_speedup"`
		GeomeanSpeedup float64 `json:"geomean_speedup"`
	}
	if json.Unmarshal([]byte(s.ResultJSON), &res) != nil {
		return false
	}
	if res.Verdict == "PASS_FASTER" {
		return true
	}
	// On full-shape 1-shot quick, single micro-shape timing jitter can report PASS_SLOWER_ON_TAIL
	// even when geomean against parent is +2%+ faster; let free multi-pair T2 score decide cleanly.
	if res.Verdict == "PASS_SLOWER_ON_TAIL" && res.AllCases && (res.ParentSpeedup >= 1.02 || (res.ParentSpeedup == 0 && res.GeomeanSpeedup >= 1.05)) {
		return true
	}
	return false
}
