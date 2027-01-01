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
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CampaignParent is the source to edit next.
type CampaignParent struct {
	ID         string  `json:"id"`
	SourcePath string  `json:"source_path"` // read-only: copy it, then edit the copy
	Source     string  `json:"source,omitempty"`
	GainPct    float64 `json:"gain_vs_baseline_pct"`
	Profile    string  `json:"profile,omitempty"` // taken when the engine scored it
}

// CampaignDirection is the suggestion of the search policy.
type CampaignDirection struct {
	Family      string `json:"family"`
	TargetCases []int  `json:"target_cases"`
	Why         string `json:"why"`
}

// CampaignCase shows how far a case has come.
type CampaignCase struct {
	Case       int     `json:"case"`
	BaselineUs float64 `json:"baseline_us,omitempty"`
	BestUs     float64 `json:"best_us,omitempty"`
	Speedup    float64 `json:"speedup,omitempty"`
	HeadroomUs float64 `json:"headroom_us,omitempty"`
}

// FailedDirection is a family that earlier measurements speak against.
type FailedDirection struct {
	Family    string   `json:"family"`
	Status    string   `json:"status"` // CLOSED_REFUTED | RE_OPENABLE | REFUTED_ON_OTHER_PARENT
	Cases     []string `json:"cases"`
	ScopeNote string   `json:"scope_note,omitempty"`
}

// SubmissionView is a submission as the agent sees it.
type SubmissionView struct {
	ID                string          `json:"id"`
	Purpose           string          `json:"purpose"`
	State             string          `json:"state"`
	Phase             string          `json:"phase,omitempty"`
	ElapsedSec        float64         `json:"elapsed_sec,omitempty"`
	ParentID          string          `json:"parent_id,omitempty"`
	SourceSHA256      string          `json:"source_sha256,omitempty"`
	Family            string          `json:"family,omitempty"`
	Hypothesis        string          `json:"hypothesis,omitempty"`
	Cases             json.RawMessage `json:"cases,omitempty"`
	Result            json.RawMessage `json:"result,omitempty"`
	Failure           string          `json:"failure,omitempty"` // why the kernel failed; only where Result is shortened
	Reason            string          `json:"reason,omitempty"`
	GPUMillis         int64           `json:"gpu_ms"`
	GPULockWaitMillis int64           `json:"gpu_lock_wait_ms,omitempty"`
}

func submissionElapsedSec(s store.Submission, now time.Time) float64 {
	startRaw := s.StartedAt
	if startRaw == "" {
		startRaw = s.CreatedAt
	}
	t0, err := time.Parse(time.RFC3339Nano, startRaw)
	if err != nil {
		return 0
	}
	end := now
	if s.FinishedAt != "" {
		if t1, ferr := time.Parse(time.RFC3339Nano, s.FinishedAt); ferr == nil {
			end = t1
		}
	}
	if end.Before(t0) {
		return 0
	}
	return math.Round(end.Sub(t0).Seconds()*10) / 10
}

func newSubmissionView(s store.Submission) SubmissionView {
	return SubmissionView{ID: s.ID, Purpose: s.Purpose, State: s.State,
		ElapsedSec: submissionElapsedSec(s, time.Now()), ParentID: s.ParentID, SourceSHA256: s.SourceSHA256,
		Family: s.Family, Hypothesis: s.Hypothesis, Reason: s.Reason, GPUMillis: s.GPUMillis, GPULockWaitMillis: s.GPULockWaitMillis}
}

// RegressedCase highlights a shape where the current best candidate is >=2% slower than an earlier verified ledger node.
type RegressedCase struct {
	Case               int     `json:"case"`
	CurrentUs          float64 `json:"current_us"`
	ArchiveBestUs      float64 `json:"archive_best_us"`
	FasterCandidateID  string  `json:"faster_candidate_id"`
	RatioToArchiveBest float64 `json:"ratio_to_archive_best"`
}

// CampaignNextView is the reply of Start and Next.
type CampaignNextView struct {
	Campaign           string                    `json:"campaign"`
	State              string                    `json:"state"`
	Arch               string                    `json:"arch,omitempty"`
	ObjectiveMode      string                    `json:"objective_mode,omitempty"`
	HardwareFacts      []string                  `json:"hardware_facts,omitempty"`
	T0Redlines         []string                  `json:"t0_redlines,omitempty"`
	RecommendedKBCards []string                  `json:"recommended_kb_cards,omitempty"`
	SameTaskKBCards    []string                  `json:"same_task_kb_cards,omitempty"` // cards about this very operator
	MemoryRoutes       []string                  `json:"memory_routes,omitempty"`      // compact L0 memory routes scoped to arch & holdout
	AnchorCases        []int                     `json:"anchor_cases,omitempty"`
	Parent             CampaignParent            `json:"parent"`
	Direction          CampaignDirection         `json:"direction"`
	Champion           *RetestedCandidate        `json:"best_so_far,omitempty"`
	Cases              []CampaignCase            `json:"cases"`
	LaggingCases       []CampaignCase            `json:"lagging_cases,omitempty"`
	RegressedCases     []RegressedCase           `json:"regressed_cases,omitempty"`
	Workloads          []string                  `json:"workloads"`
	WorkloadsPath      string                    `json:"workloads_path,omitempty"`
	JudgeContract      []string                  `json:"judge_contract,omitempty"`
	BaselineProfile    string                    `json:"baseline_profile,omitempty"`
	BaselineIRPath     string                    `json:"baseline_ir_path,omitempty"` // lowered code of the baseline
	ParentIRPath       string                    `json:"parent_ir_path,omitempty"`   // lowered code of the parent, when that is not the baseline
	BestProfile        string                    `json:"best_profile,omitempty"`     // only when best_so_far is not the parent
	PriorExperience    string                    `json:"prior_experience,omitempty"`
	Headroom           []string                  `json:"headroom,omitempty"`
	FailedDirections   []FailedDirection         `json:"failed_directions,omitempty"`
	BehavioralRubrics  []rsi.BehavioralRubric    `json:"behavioral_rubrics,omitempty"`
	ArchivePivot       *ArchivePivotSuggestion   `json:"archive_pivot,omitempty"`
	ResidualDiagnosis  *datarsi.TeacherDiagnosis `json:"residual_diagnosis,omitempty"`
	ActiveFrictions    []string                  `json:"active_frictions,omitempty"`
	GroundedSpans      []codeslice.GroundedSpan  `json:"grounded_spans,omitempty"`
	Recent             []SubmissionView          `json:"recent,omitempty"`
	Pending            []string                  `json:"pending,omitempty"`
	InFlight           []SubmissionView          `json:"in_flight,omitempty"`
	Budget             CampaignBudget            `json:"budget"`
	UnsealedFiles      []string                  `json:"unsealed_judge_files,omitempty"` // a change to them goes unnoticed
	NextStep           string                    `json:"next_step"`
	hints              []string
}

// ToolHints implements tools.HintCarrier so MCP hosts receive throttled guidance in a separate <hint> block.
func (v CampaignNextView) ToolHints() []string { return v.hints }

// WarmBaselineProfile eagerly captures baseline-profile.txt on the root kernel when no baseline profile
// exists yet, so Turn 1 of an external agent session starts directly from profiler-verified hotspots.
func (s *CampaignService) WarmBaselineProfile(ctx context.Context, campaignID string) {
	if s == nil {
		return
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return
	}
	defer closeDB()
	if _, serr := os.Stat(filepath.Join(o.Dir, "eval", "baseline-profile.txt")); serr == nil {
		return
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return
	}
	defer closeAll()
	if !r.canProfile() {
		return
	}
	r.loadBaselineProfile(ctx, true)
}

const recentSubmissions = 5

// Next suggests a parent and a direction from the current ledger, pumping queued work and updating hint/attribution watermarks.
func (s *CampaignService) Next(ctx context.Context, a tools.CampaignNextArgs) (any, error) {
	return s.next(ctx, a, nil)
}

// next is Next, and first adds what only the first view of a campaign tells. It returns the hint that leads that view.
func (s *CampaignService) next(ctx context.Context, a tools.CampaignNextArgs, first func(v *CampaignNextView) string) (any, error) {
	o, c, closeDB, err := s.openPumped(ctx, a.Campaign)
	if err != nil {
		return nil, err
	}
	defer closeDB()
	budget, err := o.budget(ctx)
	if err != nil {
		return nil, err
	}
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return nil, err
	}
	defer closeAll()

	r.mu.Lock()
	snap := r.buildSnapshotLocked(r.bandit.Steps)
	r.mu.Unlock()
	out := CampaignNextView{
		Campaign:        o.ID,
		State:           c.State,
		Arch:            campaignArchName(r.cfg),
		ObjectiveMode:   objectiveName(r.cfg.ObjectiveMode),
		Budget:          budget,
		Direction:       CampaignDirection{Family: snap.rec.Family, TargetCases: snap.rec.TargetCases, Why: snap.rec.Rationale},
		BaselineProfile: clipMiddle(r.cfg.ProfileSummary, 1500),
		Headroom:        r.headroomLines,
		UnsealedFiles:   o.spec.Unsealed,
	}
	if out.Arch == "" {
		out.Arch = campaignArchName(o.spec.Optimize)
	}
	archSpec := r.cfg.ArchSpec
	if archSpec == nil {
		archSpec = o.spec.Optimize.ArchSpec
	}
	factSpec, err := r.withProfileFacts(archSpec)
	if err != nil {
		return nil, err
	}
	out.HardwareFacts = buildHardwareFacts(factSpec)
	parent := r.arch.byID[snap.parentID]
	out.Parent = CampaignParent{ID: parent.ID, SourcePath: parent.SourcePath, GainPct: round3(parent.SpeedupPct)}
	out.BaselineIRPath = nonEmpty(findCachedIRForSHA(o.Dir, o.contract.BaselineSHA256), strings.TrimSpace(r.cfg.IRFilePath))
	if parentSHA := hashContent(snap.parentSource); parentSHA != o.contract.BaselineSHA256 {
		out.ParentIRPath = findCachedIRForSHA(o.Dir, parentSHA)
	}
	if best := r.arch.Best(); best != nil && best.ID != "root" {
		out.Champion = &RetestedCandidate{ID: best.ID, GainPct: round3(best.SpeedupPct), Confirmed: best.Confirmed != nil && *best.Confirmed}
	}
	pol := s.activeHintPolicy()
	out.Cases = r.caseProgress()
	out.LaggingCases = laggingCampaignCases(out.Cases, out.Champion != nil)
	out.RegressedCases = r.regressedCasesWithThreshold(pol.SynthHeadroomPct)
	out.AnchorCases = selectAnchorCasesWithSmoke(r.cfg.Cases, out.LaggingCases, o.Dir)
	out.FailedDirections = r.failedDirections(hashContent(snap.parentSource), snap.parentSource)
	if r.lh != nil {
		out.PriorExperience = clipMiddle(strings.TrimSpace(r.lh.ActiveHint()), activeHintMaxBytes)
		s.recordSessionRefs(ctx, o.Dir, filterVisibleExperienceRefs(out.PriorExperience, recalledSessionRefs(r.lh))...)
	}
	out.Workloads, out.WorkloadsPath = o.workloads()

	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return nil, err
	}
	firstScreen := true // until the agent submits; a warm start is the engine's own submission
	var recentSubs []store.Submission
	for _, sub := range subs {
		firstScreen = firstScreen && sub.ExemptReason == exemptWarmStart
		switch {
		case !sub.Terminal():
			out.Pending = append(out.Pending, sub.ID)
			out.InFlight = append(out.InFlight, newSubmissionView(sub))
		default:
			recentSubs = append(recentSubs, sub)
			switch {
			case sub.ID == nonEmpty(prunedFrom(out.Parent.ID), out.Parent.ID):
				out.Parent.Profile = submissionProfileWithDir(o.Dir, sub)
			case out.Champion != nil && sub.ID == nonEmpty(prunedFrom(out.Champion.ID), out.Champion.ID):
				out.BestProfile = submissionProfileWithDir(o.Dir, sub)
			}
		}
	}
	for _, sub := range recentSubs[max(0, len(recentSubs)-recentSubmissions):] {
		out.Recent = append(out.Recent, summarizeSubmission(sub))
	}
	if firstScreen {
		out.JudgeContract = o.judgeContractLines()
		out.T0Redlines = buildT0Redlines(o.spec.Optimize)
		var kerr error
		out.RecommendedKBCards, kerr = firstScreenKBIndex(r.cfg.KBStore, out.Arch, firstScreenTaskPath(o.spec.Optimize), snap.parentSource, store.RSIDir(s.Root), holdoutTask(o.spec.Optimize))
		if kerr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "ratchet:read_failed", kerr)
		}
		if !o.spec.Optimize.KBHoldoutSameTask {
			sameTask := nonEmpty(o.spec.Optimize.taskName, verify.CanonicalTaskName(nonEmpty(o.spec.Optimize.originControlPath, o.spec.Optimize.ControlPath)))
			out.SameTaskKBCards = r.cfg.KBStore.SameTaskCards(sameTask)
		}
		var firstRefs []string
		for _, line := range out.RecommendedKBCards {
			if lb := strings.IndexByte(line, '['); lb >= 0 {
				if rb := strings.IndexByte(line[lb:], ']'); rb > 1 {
					firstRefs = append(firstRefs, "kb_idx:"+line[lb+1:lb+rb])
				}
			}
		}
		if len(firstRefs) > 0 {
			s.recordSessionRefs(ctx, o.Dir, firstRefs...)
		}
		evicted, _, merr := kb.LoadRatchetFilter(store.RSIDir(s.Root))
		if merr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:memory_routes_failed", merr)
		} else {
			taskOrPath := nonEmpty(o.spec.Optimize.taskName, nonEmpty(o.spec.Optimize.originControlPath, o.spec.Optimize.ControlPath))
			routeState := verify.ProjectGuardState(verify.GuardProjectionInput{
				Arch:         out.Arch,
				TaskOrPath:   taskOrPath,
				Source:       snap.parentSource,
				WorkloadTags: adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
				Constants:    memory.ExtractKernelScopeConstants(snap.parentSource),
			})
			scope := memory.RecallOptions{
				Arch:            out.Arch,
				HoldoutTask:     holdoutTask(o.spec.Optimize),
				AllowCampaignID: o.ID,
				ExcludedIDs:     evicted,
				GuardState:      &routeState,
			}
			if r.cfg.MemoryStore != nil {
				routes, auditRefs, rerr := r.cfg.MemoryStore.RoutesForScope(scope, 900)
				if rerr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:memory_routes_failed", rerr)
				} else if len(routes) > 0 {
					out.MemoryRoutes = routes
					if len(auditRefs) > 0 {
						s.recordSessionRefs(ctx, o.Dir, auditRefs...)
					}
				}
			}
			line, aerr := s.pastAttemptsRoute(ctx, o.ID, verify.CanonicalTaskName(taskOrPath), scope)
			if aerr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "recall:attempts_unreadable", aerr)
			}
			if line != "" {
				out.MemoryRoutes = append(out.MemoryRoutes, line)
			}
		}
		if len(snap.parentSource) > 0 && len(snap.parentSource) <= 6144 {
			out.Parent.Source = snap.parentSource
		}
	}
	out.BehavioralRubrics = rsi.DiagnoseCampaignSubmissionsWithPolicy(
		subs,
		adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
		pol.MaxFailedRepairs,
	)
	trailingBarren := computeTrailingBarren(subs)
	out.ArchivePivot = selectHeterogeneousArchivePivot(r.arch, r.cfg.Cases, trailingBarren, pol.StagnationPivotTurns)
	out.ResidualDiagnosis = buildOnlineResidualDiagnosis(subs, out.Champion != nil, trailingBarren, pol.StagnationPivotTurns)
	if out.Parent.SourcePath != "" {
		activeProf := out.BestProfile
		if strings.TrimSpace(activeProf) == "" {
			activeProf = out.Parent.Profile
		}
		if strings.TrimSpace(activeProf) == "" {
			activeProf = out.BaselineProfile
		}
		if spans, gerr := codeslice.GroundHotspots(out.Parent.SourcePath, out.Direction.Family+" "+out.Direction.Why, activeProf, 3); gerr == nil && len(spans) > 0 {
			out.GroundedSpans = spans
		}
	}
	if frs, ferr := o.DB.ListActiveRecurringFrictions(ctx, o.ID, 2); ferr == nil && len(frs) > 0 {
		var structural, other []string
		for _, f := range frs {
			line := fmt.Sprintf("[%s x%d] %s", nonEmpty(f.PatternKey, f.Signature), f.Hits, compactRecentField(f.Text, 140, "..."))
			if strings.TrimSpace(f.Workaround) != "" {
				line += " (workaround: " + compactRecentField(f.Workaround, 80, "...") + ")"
			}
			isStructural := f.CrossCampaign || f.Hits >= 3 ||
				f.Kind == "tool-failure" || f.Kind == "missing-capability" ||
				f.Kind == "rule-conflict" || f.Kind == "hook-false-positive"
			if isStructural {
				structural = append(structural, line)
			} else {
				other = append(other, line)
			}
		}
		for _, line := range append(structural, other...) {
			if len(out.ActiveFrictions) >= 2 {
				break
			}
			out.ActiveFrictions = append(out.ActiveFrictions, line)
		}
	}
	switch {
	case c.State != "active":
		out.NextStep = "This campaign is closed. campaign_finish returns its report."
		if o.launcherFinishes {
			out.NextStep = "This campaign is closed. End your session."
		}
	case budget.Exhausted:
		out.NextStep = o.budgetSpentStep()
	case budget.TooLateToScore:
		out.NextStep = "Too little time is left for another score. " + o.finishStep()
	case len(rsi.TrailingSlowerStreak(subs)) >= 3:
		slower := rsi.TrailingSlowerStreak(subs)
		out.NextStep = fmt.Sprintf(
			"STALL (%d consecutive slower submissions: %s). Stop retuning BLOCK/warps/knobs on this layout: call campaign_restore_parent(path=<file>, parent=%q) and switch parallelization axis, loop reduction structure, or kernel split/fusion decomposition.",
			len(slower), strings.Join(slower, ", "), parent.ID,
		)
	case out.ArchivePivot != nil:
		msg := fmt.Sprintf("Stagnation detected (%d barren turns). Pivot to older archive parent=%s (%s)", trailingBarren, out.ArchivePivot.ParentID, out.ArchivePivot.Why)
		if len(out.ArchivePivot.WinCases) > 0 {
			msg += " or run campaign_sweep to synthesize specialists."
		} else {
			msg += "."
		}
		if verify.InferBackendFromArch(out.Arch) == "maca" && strings.EqualFold(filepath.Ext(o.spec.Optimize.ControlPath), ".py") {
			msg += " For C600 DSL compiler ceilings, inspect kb_get(id=\"karsi::maca.c600.tilelang-and-cpp-lowering\") for mxcc --dlink-asm and native MACA C++ lowering."
		}
		out.NextStep = msg
	case len(out.Pending) > 0:
		out.NextStep = fmt.Sprintf(
			"Submission(s) %v are still evaluating. Call campaign_result(submission=%q) to await the verdict before editing %s.",
			out.Pending, out.Pending[len(out.Pending)-1], parent.ID,
		)
	default:
		if o.launcherFinishes {
			out.NextStep = fmt.Sprintf("Edit your workspace kernel via campaign_submit(path=%s, parent=%q, edits=[...]) (or call campaign_restore_parent to reset it).", o.fileArg(), parent.ID)
		} else {
			out.NextStep = "Copy parent.source_path to your workspace and edit the copy, then call campaign_submit with parent=" + parent.ID + "."
		}
	}
	var lead []string
	if first != nil {
		lead = []string{first(&out)}
	}
	if c.State == "active" {
		out.hints = throttleNextHints(o.Dir, out, lead...)
	} else {
		out.hints = tools.ClampHints(lead)
	}
	return out, nil
}

func submissionProfile(s store.Submission) string {
	var res struct {
		Profile string `json:"profile"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &res)
	return clipMiddle(res.Profile, 1500)
}

func cachedProfilePath(campaignDir, sha string) string {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(sha) == "" {
		return ""
	}
	return filepath.Join(campaignDir, "profiles", sha+".txt")
}

func readCachedSourceProfile(campaignDir, sha string) string {
	p := cachedProfilePath(campaignDir, sha)
	if p == "" {
		return ""
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	return clipMiddle(strings.TrimSpace(string(b)), 1500)
}

func writeCachedSourceProfile(campaignDir, sha, text string) error {
	p := cachedProfilePath(campaignDir, sha)
	if p == "" || strings.TrimSpace(text) == "" {
		return nil
	}
	return proc.WriteFileAtomic(p, []byte(text), 0o644)
}

func submissionProfileWithDir(campaignDir string, s store.Submission) string {
	if p := submissionProfile(s); p != "" && !strings.HasPrefix(p, "not available:") {
		return p
	}
	if cached := readCachedSourceProfile(campaignDir, s.SourceSHA256); cached != "" {
		return cached
	}
	return submissionProfile(s)
}

func (r *optimizeRun) caseProgress() []CampaignCase {
	root := r.arch.byID["root"]
	best := r.arch.Best()
	out := make([]CampaignCase, 0, len(r.cfg.Cases))
	for _, cid := range r.cfg.Cases {
		cc := CampaignCase{Case: cid, HeadroomUs: round3(r.headroomUs[cid])}
		if root != nil {
			cc.BaselineUs = round3(root.CaseLatenciesUs[cid])
		}
		if best != nil {
			cc.BestUs = round3(best.CaseLatenciesUs[cid])
		}
		if cc.BaselineUs > 0 && cc.BestUs > 0 {
			cc.Speedup = round3(cc.BaselineUs / cc.BestUs)
		}
		out = append(out, cc)
	}
	return out
}

// laggingCampaignCases spotlights up to 5 lowest-speedup shapes once a non-root champion exists,
// so multi-shape geomean campaigns immediately surface tail shapes dragging down the geomean.
func laggingCampaignCases(cases []CampaignCase, hasNonRootBest bool) []CampaignCase {
	if !hasNonRootBest || len(cases) <= 1 {
		return nil
	}
	scored := make([]CampaignCase, 0, len(cases))
	for _, cc := range cases {
		if cc.Speedup > 0 {
			scored = append(scored, cc)
		}
	}
	if len(scored) <= 1 {
		return nil
	}
	slices.SortFunc(scored, func(a, b CampaignCase) int {
		if a.Speedup < b.Speedup {
			return -1
		}
		if a.Speedup > b.Speedup {
			return 1
		}
		return a.Case - b.Case
	})
	limit := min(len(scored), 5)
	return scored[:limit]
}

// withProfileFacts completes a spec that names the chip but has no measured limits, from the hardware profile of
// that chip. Only the agent reads the result: the judge keeps the settings that the campaign locked.
func (r *optimizeRun) withProfileFacts(spec *verify.ArchSpec) (*verify.ArchSpec, error) {
	if spec == nil || spec.CopyBandwidthGBPS != nil || r.cfg.MemoryStore == nil || !verify.IsConcreteArchTag(spec.Name) {
		return spec, nil
	}
	fp := memory.EnvFingerprint{Hardware: memory.HardwareFingerprint{Arch: spec.Name}}
	prof, ok, err := r.cfg.MemoryStore.MatchHardwareProfile(fp, memory.DiscoverPublicHardwareDir(r.cfg.HardwareDir))
	if err != nil || !ok {
		return spec, err
	}
	return prof.MergeArchSpec(spec), nil
}

func buildHardwareFacts(arch *verify.ArchSpec) []string {
	if arch == nil || strings.TrimSpace(arch.Name) == "" {
		return nil
	}
	var parts []string
	parts = append(parts, fmt.Sprintf("arch=%s", arch.Name))
	if arch.NumCUs != nil && *arch.NumCUs > 0 {
		parts = append(parts, fmt.Sprintf("CUs/SMs=%d", *arch.NumCUs))
	}
	if arch.WarpSize != nil && *arch.WarpSize > 0 {
		parts = append(parts, fmt.Sprintf("warp/wave=%d", *arch.WarpSize))
	}
	smemKiB := 0.0
	if arch.MaxSharedMemPerWorkgroupBytes != nil && *arch.MaxSharedMemPerWorkgroupBytes > 0 {
		smemKiB = float64(*arch.MaxSharedMemPerWorkgroupBytes) / 1024.0
		parts = append(parts, fmt.Sprintf("max_smem/CTA=%.0f KiB", smemKiB))
	} else if arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 {
		smemKiB = float64(*arch.MaxSharedMemPerCUBytes) / 1024.0
		parts = append(parts, fmt.Sprintf("max_smem/CU=%.0f KiB", smemKiB))
	}
	l2MiB := 0.0
	if arch.L2CacheBytes != nil && *arch.L2CacheBytes > 0 {
		l2MiB = float64(*arch.L2CacheBytes) / (1024.0 * 1024.0)
		parts = append(parts, fmt.Sprintf("on_chip_cache=%.1f MiB", l2MiB))
	}
	if arch.CopyBandwidthGBPS != nil && *arch.CopyBandwidthGBPS > 0 {
		parts = append(parts, fmt.Sprintf("dram_bw=%.0f GB/s", *arch.CopyBandwidthGBPS))
	}
	if arch.PeakGFLOPS != nil && *arch.PeakGFLOPS > 0 {
		parts = append(parts, fmt.Sprintf("peak=%.1f TFLOPS", *arch.PeakGFLOPS/1000.0))
	}
	facts := []string{strings.Join(parts, ", ")}
	if l2MiB > 0 {
		cus := uint64(0)
		if arch.NumCUs != nil {
			cus = *arch.NumCUs
		}
		if cus > 0 {
			facts = append(facts, fmt.Sprintf("Cache & grid rule: working sets < %.0f MiB fit on-chip cache (do NOT force evict_first below %.0f MiB); prefer loop-free 1D/2D aligned static grids (num_warps=4..8) for elementwise/activation ops, and reserve persistent CU-multiple grids (%d CUs, >= 4 warps/CU) for heavy reductions or multi-pass state reuse.", l2MiB*0.85, l2MiB*0.85, cus))
		} else {
			facts = append(facts, fmt.Sprintf("Cache rule: working sets < %.0f MiB fit on-chip cache (do NOT force evict_first below %.0f MiB).", l2MiB*0.85, l2MiB*0.85))
		}
	}
	if smemKiB > 0 && smemKiB <= 64.0 {
		facts = append(facts, fmt.Sprintf("Shared/LDS hard ceiling: %.0f KiB per CTA — for wide tiles (e.g. D=512 tl.dot), keep BLOCK_N <= 32 with num_stages=1 (or chunk D in 128/256 slices) so operand staging never exceeds %.0f KiB OutOfResources.", smemKiB, smemKiB))
	}
	return facts
}

func selectAnchorCasesWithSmoke(cases []int, lagging []CampaignCase, campaignDir string) []int {
	if campaignDir != "" {
		if b, err := os.ReadFile(filepath.Join(campaignDir, "workloads.json")); err == nil {
			var rep adapter.WorkloadReport
			if json.Unmarshal(b, &rep) == nil && len(rep.SmokeCases) > 0 {
				caseSet := make(map[int]bool, len(cases))
				for _, c := range cases {
					caseSet[c] = true
				}
				var smoke []int
				seen := make(map[int]bool)
				for _, sc := range rep.SmokeCases {
					if caseSet[sc] && !seen[sc] {
						seen[sc] = true
						smoke = append(smoke, sc)
					}
				}
				if len(smoke) > 0 && len(smoke) < len(cases) {
					slices.Sort(smoke)
					return smoke
				}
			}
		}
	}
	return selectAnchorCases(cases, lagging)
}

func selectAnchorCases(cases []int, lagging []CampaignCase) []int {
	if len(cases) <= 8 {
		return nil
	}
	ordered := slices.Clone(cases)
	slices.Sort(ordered)
	const anchors = 5
	picked := make([]int, 0, anchors+1)
	seen := make(map[int]bool, anchors+1)
	for i := 0; i < anchors; i++ {
		idx := i * (len(ordered) - 1) / (anchors - 1)
		cid := ordered[idx]
		if !seen[cid] {
			seen[cid] = true
			picked = append(picked, cid)
		}
	}
	for _, lc := range lagging {
		if !seen[lc.Case] {
			seen[lc.Case] = true
			picked = append(picked, lc.Case)
			break
		}
	}
	slices.Sort(picked)
	return picked
}

func (r *optimizeRun) regressedCases() []RegressedCase {
	return r.regressedCasesWithThreshold(2.0)
}

func (r *optimizeRun) regressedCasesWithThreshold(minHeadroomPct float64) []RegressedCase {
	if minHeadroomPct <= 0 || minHeadroomPct >= 50 {
		minHeadroomPct = 2.0
	}
	maxRatio := 1.0 - minHeadroomPct/100.0
	best := r.arch.Best()
	if best == nil || best.ID == "root" || len(best.CaseLatenciesUs) == 0 {
		return nil
	}
	var out []RegressedCase
	for _, cid := range r.cfg.Cases {
		curUs := best.CaseLatenciesUs[cid]
		if curUs <= 0 {
			continue
		}
		bestArchUs := curUs
		bestArchID := best.ID
		for _, cand := range r.arch.All {
			if cand == nil || (cand.ID != "root" && (!cand.Valid || cand.StaleSource != "")) {
				continue
			}
			u := cand.CaseLatenciesUs[cid]
			if u > 0 && u < bestArchUs {
				bestArchUs = u
				bestArchID = cand.ID
			}
		}
		ratio := bestArchUs / curUs
		if bestArchID != best.ID && ratio < maxRatio {
			out = append(out, RegressedCase{
				Case:               cid,
				CurrentUs:          round3(curUs),
				ArchiveBestUs:      round3(bestArchUs),
				FasterCandidateID:  bestArchID,
				RatioToArchiveBest: round3(ratio),
			})
		}
	}
	slices.SortFunc(out, func(a, b RegressedCase) int {
		if a.RatioToArchiveBest < b.RatioToArchiveBest {
			return -1
		}
		if a.RatioToArchiveBest > b.RatioToArchiveBest {
			return 1
		}
		return a.Case - b.Case
	})
	if len(out) > 6 {
		out = out[:6]
	}
	return out
}

func (r *optimizeRun) failedDirections(parentSHA, parentSource string) []FailedDirection {
	if r.cfg.MemoryStore == nil {
		return nil
	}
	baselineSHA := ""
	if r.cfg.ControlPath != "" {
		if raw, rerr := os.ReadFile(r.cfg.ControlPath); rerr == nil && len(raw) > 0 {
			baselineSHA = hashContent(string(raw))
		}
	}
	rep, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{
		ParentSHA256:   parentSHA,
		CurrentSource:  parentSource,
		Arch:           campaignArchName(r.cfg),
		BaselineSHA256: baselineSHA,
	})
	if err != nil {
		return nil
	}
	want := make(map[string]bool, len(r.cfg.Cases))
	for _, c := range r.cfg.Cases {
		want[fmt.Sprint(c)] = true
	}
	found := make(map[[2]string][]string)
	for fam, row := range rep.Matrix {
		for cid, status := range row {
			if want[cid] && (status == "CLOSED_REFUTED" || status == memory.StatusReopenable || status == memory.StatusRefutedElsewhere) {
				k := [2]string{fam, status}
				found[k] = append(found[k], cid)
			}
		}
	}
	out := make([]FailedDirection, 0, len(found))
	for k, cases := range found {
		slices.Sort(cases)
		out = append(out, FailedDirection{Family: k[0], Status: k[1], Cases: cases, ScopeNote: rep.ScopeNotes[k[0]]})
	}
	slices.SortFunc(out, func(a, b FailedDirection) int { return strings.Compare(a.Status+a.Family, b.Status+b.Family) })
	return out[:min(len(out), 12)]
}

// workloads renders the input statistics taken at the start, one compact line per case (up to 16 cases)
// so standard multi-shape benchmarks never truncate mid-suite or force a 15 KB raw workloads.json read.
func (o *openCampaign) workloads() (lines []string, path string) {
	path = filepath.Join(o.Dir, "workloads.json")
	var rep adapter.WorkloadReport
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return []string{"The GPU was busy at the start. The input statistics come with the first evaluation."}, ""
	}
	if err == nil {
		err = json.Unmarshal(b, &rep)
	}
	if err != nil {
		return []string{adapter.NoWorkloadData + ": " + err.Error()}, ""
	}
	if !rep.Available {
		note := rep.Note
		if note == "" {
			note = adapter.NoWorkloadData
		}
		return []string{note}, ""
	}
	const maxCaseLines = 16
	for _, c := range rep.Cases {
		if len(c.Tensors) == 0 {
			continue
		}
		if len(lines) == maxCaseLines {
			if o.launcherFinishes {
				return append(lines, fmt.Sprintf("... (%d additional cases omitted)", len(rep.Cases)-maxCaseLines)), ""
			}
			return append(lines, "... the rest is in workloads_path"), path
		}
		parts := make([]string, 0, len(c.Tensors))
		for _, t := range c.Tensors {
			parts = append(parts, describeTensor(t))
		}
		lines = append(lines, fmt.Sprintf("case %d: %s", c.Case, strings.Join(parts, "; ")))
	}
	if o.launcherFinishes {
		return lines, ""
	}
	return lines, path
}

// judgeContractLines formats the optional evaluator-measured judge contract from workloads.json.
// Returns nil when the adapter did not emit a judge_contract section (legacy adapters remain unchanged).
func (o *openCampaign) judgeContractLines() []string {
	path := filepath.Join(o.Dir, "workloads.json")
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var rep adapter.WorkloadReport
	if json.Unmarshal(b, &rep) != nil || rep.JudgeContract == nil {
		return nil
	}
	jc := rep.JudgeContract
	var lines []string
	if len(jc.Outputs) > 0 {
		parts := make([]string, 0, len(jc.Outputs))
		for _, out := range jc.Outputs {
			s := fmt.Sprintf("%s %s%v", out.Name, out.DType, out.Shape)
			if out.Case > 0 {
				s += fmt.Sprintf(" (case %d)", out.Case)
			}
			parts = append(parts, s)
		}
		lines = append(lines, "outputs: "+strings.Join(parts, "; "))
	}
	if len(jc.Tolerances) > 0 {
		lines = append(lines, "tolerances: "+strings.Join(jc.Tolerances, "; "))
	}
	if len(jc.AdversarialChecks) > 0 {
		lines = append(lines, "adversarial checks: "+strings.Join(jc.AdversarialChecks, ", "))
	}
	if p := jc.PrecisionProbe; p != nil {
		if p.HasMatmul {
			s1 := p.SingleBF16
			if p.SingleBF16Detail != "" && p.SingleBF16Detail != p.SingleBF16 {
				s1 += " (" + p.SingleBF16Detail + ")"
			}
			s2 := p.DualBF16
			if p.DualBF16Detail != "" && p.DualBF16Detail != p.DualBF16 {
				s2 += " (" + p.DualBF16Detail + ")"
			}
			lines = append(lines, fmt.Sprintf("precision probe (runtime matmul operands): single_bf16=%s; dual_bf16=%s", s1, s2))
		} else if p.Note != "" {
			lines = append(lines, "precision probe: "+p.Note)
		}
	}
	return lines
}

func describeTensor(t adapter.WorkloadTensor) string {
	out := fmt.Sprintf("%s %s%v", t.Name, t.DType, t.Shape)
	if len(t.Stride) > 0 {
		out += fmt.Sprintf(" stride%v", t.Stride)
	}
	if t.ValidFraction != nil {
		out += fmt.Sprintf(" valid=%.1f%%", 100**t.ValidFraction)
	}
	if len(t.RowLength) > 0 {
		b, _ := json.Marshal(t.RowLength)
		out += " row_length=" + string(b)
	}
	if t.ConsecutiveFraction != nil {
		out += fmt.Sprintf(" consecutive=%.1f%%", 100**t.ConsecutiveFraction)
	}
	if t.SyntheticValues {
		out += " (random values)"
	} else {
		var metaParts []string
		if vr := strings.TrimSpace(t.ValidRule); vr != "" {
			metaParts = append(metaParts, vr)
		}
		if t.Min != nil && t.Max != nil {
			isInt := strings.Contains(strings.ToLower(t.DType), "int") ||
				(*t.Min == math.Trunc(*t.Min) && *t.Max == math.Trunc(*t.Max) && math.Abs(*t.Min) < 1e12 && math.Abs(*t.Max) < 1e12)
			if isInt {
				metaParts = append(metaParts, fmt.Sprintf("range=[%.0f..%.0f]", *t.Min, *t.Max))
			} else {
				metaParts = append(metaParts, fmt.Sprintf("range=[%.4g..%.4g]", *t.Min, *t.Max))
			}
		}
		if len(metaParts) > 0 {
			out += " (" + strings.Join(metaParts, ", ") + ")"
		}
	}
	return out
}
