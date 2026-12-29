package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CaseOutcome is the final measurement of one case.
type CaseOutcome struct {
	Case        int     `json:"case"`
	Verdict     string  `json:"verdict"`
	BaselineUs  float64 `json:"baseline_us,omitempty"`
	CandidateUs float64 `json:"candidate_us,omitempty"`
	GPUEventUs  float64 `json:"gpu_event_us,omitempty"`
	GainPct     float64 `json:"gain_pct"`
}

// ScoreOutcome is the full judgement of a submission.
type ScoreOutcome struct {
	Verdict             string                   `json:"verdict"`
	Accepted            bool                     `json:"accepted"` // correct and faster than its parent
	ObjectiveMode       string                   `json:"objective_mode,omitempty"`
	GainPct             float64                  `json:"gain_vs_baseline_pct"`
	ParentGainPct       float64                  `json:"gain_vs_parent_pct"`
	GeomeanSpeedup      float64                  `json:"geomean_speedup,omitempty"`
	GPUEventUs          float64                  `json:"gpu_event_us,omitempty"`
	NRegs               *int                     `json:"n_regs,omitempty"`
	NSpills             *int                     `json:"n_spills,omitempty"`
	SharedBytes         *int64                   `json:"shared_bytes,omitempty"`
	OccupancyCliff      string                   `json:"occupancy_cliff,omitempty"`
	HypothesisCheck     string                   `json:"hypothesis_check,omitempty"`
	CornerChecksPassed  *bool                    `json:"corner_checks_passed,omitempty"`
	WeightedSOL         float64                  `json:"weighted_sol,omitempty"`
	WeightedSOLPct      float64                  `json:"weighted_sol_pct,omitempty"`
	PhysicalRooflinePct float64                  `json:"physical_roofline_pct,omitempty"`
	LaunchBound         bool                     `json:"launch_bound,omitempty"`
	Buckets             []BucketPerf             `json:"buckets,omitempty"`
	Stage               string                   `json:"stage,omitempty"`
	Reason              string                   `json:"reason,omitempty"`
	Diagnostic          string                   `json:"diagnostic,omitempty"`
	MicroFailure        *harness.MicroEvalReport `json:"micro_failure,omitempty"`
	Cases               []CaseOutcome            `json:"cases,omitempty"`
	Evidence            string                   `json:"evidence,omitempty"`
	Profile             string                   `json:"profile,omitempty"` // of this kernel; campaign_next repeats it for the best one
	// The admission checks of store.PromoteGain read these after the campaign closed.
	AnomalyAudit bool    `json:"anomaly_audit,omitempty"`
	LibEffPct    float64 `json:"lib_eff_pct,omitempty"`
	RooflineRho  float64 `json:"roofline_rho,omitempty"`
}

// AblationCase bounds what a stage can cost in one case.
type AblationCase struct {
	Case      int     `json:"case"`
	ParentUs  float64 `json:"parent_us"`
	AblatedUs float64 `json:"ablated_us"`
	SavedUs   float64 `json:"saved_us"`
	SavedPct  float64 `json:"saved_pct"`
	LowPct    float64 `json:"saved_pct_low"` // the least and the most that one pair saw
	HighPct   float64 `json:"saved_pct_high"`
}

// AblationOutcome is the timing of a deliberately incomplete kernel.
type AblationOutcome struct {
	Verdict    string         `json:"verdict"` // ABLATION_TIMED | ABLATION_FAILED
	SavedPct   float64        `json:"max_gain_pct"`
	LowPct     float64        `json:"max_gain_pct_low"`
	HighPct    float64        `json:"max_gain_pct_high"`
	Pairs      int            `json:"pairs,omitempty"`
	Resolved   bool           `json:"resolved"` // every pair agrees on the sign, so the bound is more than drift
	Warnings   []string       `json:"warnings,omitempty"`
	Cases      []AblationCase `json:"cases,omitempty"`
	Diagnostic string         `json:"diagnostic,omitempty"`
	Note       string         `json:"note,omitempty"`
}

// RetestedCandidate is one candidate that got a fresh re-test.
type RetestedCandidate struct {
	ID         string  `json:"id"`
	PrunedFrom string  `json:"pruned_from,omitempty"`   // the submission this is a pruned variant of
	SourceSHA  string  `json:"source_sha256,omitempty"` // of a pruned variant, which has no submission of its own
	Confirmed  bool    `json:"confirmed"`
	GainPct    float64 `json:"gain_vs_baseline_pct"`
	Reason     string  `json:"reason,omitempty"`
	// Evidence is set when Confirmed is true. Re-tests from before it existed lack it and support no claim.
	Evidence *funnel.RetestEvidence `json:"evidence,omitempty"`
}

// ConfirmOutcome is the result of the final re-test.
type ConfirmOutcome struct {
	Verdict    string                 `json:"verdict"` // CONFIRMED | NOT_CONFIRMED | NOT_SUPPORTED (closing review)
	Champion   string                 `json:"champion,omitempty"`
	SourceSHA  string                 `json:"source_sha256,omitempty"`
	SourcePath string                 `json:"source_path,omitempty"`
	GainPct    float64                `json:"gain_vs_baseline_pct"`
	InLoopPct  float64                `json:"in_loop_gain_pct"`
	Retested   []RetestedCandidate    `json:"retested,omitempty"`
	Evidence   *funnel.RetestEvidence `json:"evidence,omitempty"`    // of the champion
	PrunedFrom string                 `json:"pruned_from,omitempty"` // set when the champion is a pruned variant of this submission
	Ablation   *FinalAblation         `json:"final_ablation,omitempty"`
}

// campaignRunConfig turns the locked settings of a campaign into the config of its judge. Everything that
// calls a model, or evaluates sources nobody submitted, is off.
func campaignRunConfig(cfg OptimizeConfig, l *campaign.Ledger, baselineSHA string) OptimizeConfig {
	if strings.TrimSpace(cfg.ObjectiveMode) == "" {
		cfg.ObjectiveMode = "geomean"
	}
	if cfg.taskName == "" {
		cfg.taskName = memory.CanonicalTaskName(cfg.ControlPath)
	}
	if cfg.originControlPath == "" {
		cfg.originControlPath = cfg.ControlPath
	}
	cfg.ControlPath = l.SourcePath(baselineSHA, filepath.Ext(cfg.ControlPath))
	cfg.StateFile = filepath.Join(l.Dir, "state.json")
	cfg.OutputDir = filepath.Join(l.Dir, "eval")
	cfg.CacheFile = ""
	cfg.Store, cfg.CampaignID, cfg.SealRoot = l.DB, l.ID, ""
	if cfg.DdminMaxTests <= 0 {
		cfg.DdminMaxTests = 8
	}
	cfg.EnableDropout, cfg.dropoutHarmfulOnly = true, true // runs inside the re-test only
	cfg.ForbidWholeFile = false                            // a submission is always a whole file; protected regions still apply
	cfg.SkipChampionConfirm = false
	return cfg
}

// openCampaignRun loads the state of a campaign. It measures nothing, except that measure allows it to
// profile a baseline that has no profile yet.
func openCampaignRun(ctx context.Context, cfg OptimizeConfig, measure bool) (*optimizeRun, error) {
	if err := commitPendingState(ctx, cfg.Store, cfg.StateFile); err != nil {
		return nil, err
	}
	r, err := newRunState(ctx, cfg)
	if err != nil {
		return nil, err
	}
	if r.ledgerDB == nil {
		r.ledgerDB = cfg.Store
	}
	r.userProfileSummary = strings.TrimSpace(cfg.ProfileSummary) != ""
	if err := r.applyLedger(ctx); err != nil {
		return nil, err
	}
	r.resolveHardwareProfile(ctx)
	r.computeHeadroom()
	r.loadBaselineProfile(ctx, measure)
	r.initLongHorizon(ctx)
	r.addIRDiagnosis()
	return r, nil
}

// applyLedger limits the archive to what the ledger accepted. An archive from before pendingState can hold a
// candidate that the ledger refused. Re-tests are not saved in it at all: they
// come from the ledger alone.
func (r *optimizeRun) applyLedger(ctx context.Context) error {
	if r.cfg.Store == nil {
		return nil
	}
	done, err := r.cfg.Store.ListSubmissions(ctx, r.campaignID, store.SubmissionDone)
	if err != nil {
		return err
	}
	vouched := make(map[string]bool, len(done))
	retests := make(map[string]RetestedCandidate)
	for _, s := range done {
		vouched[s.ID] = true
		if s.Purpose != store.PurposeConfirm {
			continue
		}
		var out ConfirmOutcome
		if err := json.Unmarshal([]byte(s.ResultJSON), &out); err != nil {
			return fmt.Errorf("submission %s has an unreadable result: %w", s.ID, err)
		}
		for _, t := range out.Retested {
			retests[t.ID] = t
		}
		// A confirmed pruned variant takes the place of its original, which was not re-tested itself.
		for _, t := range out.Retested {
			if _, own := retests[t.PrunedFrom]; t.PrunedFrom != "" && t.Confirmed && !own {
				retests[t.PrunedFrom] = RetestedCandidate{ID: t.PrunedFrom, Reason: "replaced by its pruned variant " + t.ID}
			}
		}
	}
	for _, t := range retests {
		if t.PrunedFrom == "" || !t.Confirmed || !vouched[t.PrunedFrom] {
			continue
		}
		if err := r.addPrunedVariant(t); err != nil {
			return err
		}
		vouched[t.ID] = true
	}
	for _, c := range r.arch.All {
		if c.ID != "root" && !vouched[c.ID] {
			c.StaleSource = "the ledger has no accepted result for it"
			c.Valid, c.Staged, c.Confirmed, c.CaseVerdicts = false, false, nil, nil
			continue
		}
		t, ok := retests[c.ID]
		if !ok {
			continue
		}
		c.Confirmed, c.ConfirmGainPct, c.ConfirmReason, c.ConfirmEvidence = &t.Confirmed, &t.GainPct, t.Reason, t.Evidence
		if t.Confirmed && !c.Valid { // a runner-up that only the re-test accepted
			c.Verdict, c.SpeedupPct = "GAIN", t.GainPct
		}
		c.Valid = t.Confirmed
	}
	r.arch.rebuildDerived()
	r.arch.RebuildPerCaseBest()
	return nil
}

// addPrunedVariant puts a pruned variant that an earlier re-test confirmed back into the archive. Its source
// lies with the submitted ones.
func (r *optimizeRun) addPrunedVariant(t RetestedCandidate) error {
	orig := r.arch.byID[t.PrunedFrom]
	if orig == nil || r.arch.byID[t.ID] != nil {
		return nil
	}
	v := *orig
	v.ID, v.SourceHash, v.Valid, v.EpisodeID, v.StaleSource = t.ID, t.SourceSHA, true, "", ""
	v.SourcePath = r.keptSourcePath(t.SourceSHA, filepath.Ext(orig.SourcePath))
	b, err := os.ReadFile(v.SourcePath)
	if err != nil {
		return fmt.Errorf("the source of the confirmed kernel %s is missing: %w", t.ID, err)
	}
	r.arch.Record(v, string(b))
	return nil
}

// keptSourcePath is where a campaign keeps a source with this hash. The baseline lies there too.
func (r *optimizeRun) keptSourcePath(sha, ext string) string {
	return filepath.Join(filepath.Dir(r.cfg.ControlPath), sha+ext)
}

func (r *optimizeRun) baselineProfilePath() string {
	return filepath.Join(r.outDir, "baseline-profile.txt")
}

// loadBaselineProfile reads the profile that an earlier worker kept. Without one, measure lets this worker
// take it. When the profiler fails, later submissions try again, but only a few times: each try costs GPU time.
func (r *optimizeRun) loadBaselineProfile(ctx context.Context, measure bool) {
	if r.userProfileSummary {
		return
	}
	if b, err := os.ReadFile(r.baselineProfilePath()); err == nil {
		r.cfg.ProfileSummary = string(b)
		r.addIRDiagnosis()
		return
	}
	if !measure {
		return
	}
	const maxTries = 3
	failures := r.baselineProfilePath() + ".failures"
	tried, _ := os.ReadFile(failures)
	if len(tried) >= maxTries {
		return
	}
	priorSummary := r.cfg.ProfileSummary
	r.cfg.ProfileSummary = ""
	r.profileBaseline(ctx)
	if measured := r.cfg.ProfileSummary; measured != "" {
		_ = os.WriteFile(r.baselineProfilePath(), []byte(measured), 0o644)
		if priorSummary != "" && !strings.Contains(measured, priorSummary) {
			r.cfg.ProfileSummary = measured + "\n" + priorSummary
		}
	} else {
		r.cfg.ProfileSummary = priorSummary
		if ctx.Err() == nil {
			_ = os.WriteFile(failures, append(tried, 'x'), 0o644)
		}
	}
}

// learn runs f, which teaches later work something from a result. In a campaign it waits until the ledger
// has accepted the result.
func (r *optimizeRun) learn(ctx context.Context, f func(context.Context)) {
	if r.holdLessons {
		r.lessons = append(r.lessons, f)
		return
	}
	f(ctx)
}

// evalSubmission judges one submission. An error means that the environment failed. Nothing it learns
// reaches the shared memory before the ledger has accepted the result.
func evalSubmission(ctx context.Context, cfg OptimizeConfig, s store.Submission, path string) (campaign.Evaluation, error) {
	r, err := openCampaignRun(ctx, cfg, false)
	if err != nil {
		return campaign.Evaluation{}, err
	}
	release := func() error { return nil }
	if cfg.MemoryStore != nil {
		release = cfg.MemoryStore.Hold()
	}
	r.holdLessons = true
	out, err := r.judgeSubmission(ctx, s, path)
	return campaign.Evaluation{SubmissionOutcome: out, OnAccepted: func(ctx context.Context) {
		if err := commitPendingState(ctx, cfg.Store, cfg.StateFile); err != nil {
			fmt.Fprintf(os.Stderr, "submission %s: its search state is still pending: %v\n", s.ID, err)
			recordEngineRSIFailure(ctx, cfg.Store, cfg.CampaignID, "search:state_commit_failed", err)
		}
		if err := release(); err != nil {
			fmt.Fprintf(os.Stderr, "submission %s: its experience was not kept: %v\n", s.ID, err)
		}
		for _, f := range r.lessons {
			f(ctx)
		}
	}}, err
}

func (r *optimizeRun) judgeSubmission(ctx context.Context, s store.Submission, path string) (store.SubmissionOutcome, error) {
	r.activeSubID = s.ID
	if r.probeReg != nil && r.campaignID != "" {
		r.probeReg.WithCampaign(r.campaignID, s.ID)
	}
	src, err := os.ReadFile(path)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	if s.Purpose == store.PurposeConfirm {
		return r.evalConfirm(ctx)
	}
	parentID, parentPath, err := findParent(r.arch, r.cfg.ControlPath, s.ParentID)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	parentSrc, err := os.ReadFile(parentPath)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	var cases []int
	if err := json.Unmarshal([]byte(s.CasesJSON), &cases); err != nil {
		return store.SubmissionOutcome{}, fmt.Errorf("submission %s has invalid cases: %w", s.ID, err)
	}
	if len(cases) == 0 {
		cases = r.cfg.Cases
	}
	switch s.Purpose {
	case campaign.PurposeScore:
		return r.evalScore(ctx, s, path, string(src), parentID, string(parentSrc))
	case campaign.PurposeQuick:
		return r.evalQuick(withQuickEvalParent(ctx, parentID, string(parentSrc)), string(src), cases)
	case campaign.PurposeAblate:
		return r.evalAblation(ctx, string(src), parentPath, cases)
	}
	return store.SubmissionOutcome{}, fmt.Errorf("submission %s has unknown purpose %q", s.ID, s.Purpose)
}

// findParent resolves a candidate ID to the source file it was measured from.
func findParent(arch *Archive, baselinePath, id string) (string, string, error) {
	if id == "root" || id == "baseline" {
		return "root", baselinePath, nil
	}
	var known []string
	if arch != nil {
		if c := arch.byID[id]; c != nil && c.StaleSource == "" {
			return c.ID, c.SourcePath, nil
		}
		for _, c := range arch.All {
			if c.ID != "root" && c.StaleSource == "" {
				known = append(known, c.ID)
			}
		}
	}
	if len(known) > 8 {
		known = known[len(known)-8:]
	}
	return "", "", fmt.Errorf("parent %q is not a scored candidate; use \"root\" or one of %v", id, known)
}

func outcomeJSON(state string, retryable bool, start time.Time, v any) (store.SubmissionOutcome, error) {
	b, err := json.Marshal(v)
	return store.SubmissionOutcome{State: state, Retryable: retryable, GPUMillis: time.Since(start).Milliseconds(), ResultJSON: string(b)}, err
}

func (r *optimizeRun) evalScore(ctx context.Context, s store.Submission, path, src, parentID, parentSrc string) (store.SubmissionOutcome, error) {
	start := time.Now()
	same, err := r.scoredTwin(ctx, s, path, src)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	if same != "" {
		return store.SubmissionOutcome{State: store.SubmissionVoid, GPUMillis: 1,
			Reason: "same code as an earlier candidate apart from comments and spacing: " + same}, nil
	}
	fam := strings.TrimSpace(s.Family)
	if fam == "" {
		fam = "unspecified"
	}
	c := &candidateEval{
		snap:    loopSnapshot{iter: int(s.Seq), parentID: parentID, parentSource: parentSrc},
		fam:     fam,
		outcome: &evalOutcome{},
		prop:    ProposalResponse{CandidateSource: src, Family: fam, Hypothesis: s.Hypothesis, EvidenceRefs: s.EvidenceRefs},
		id:      s.ID,
		path:    path,
	}
	r.judgeCandidate(ctx, c)
	if err := errors.Join(c.outcome.err, ctx.Err()); err != nil {
		return store.SubmissionOutcome{}, err
	}
	if !c.improvedParent {
		r.isolateFailure(ctx, c)
	}
	out := ScoreOutcome{
		Verdict:            c.verdict,
		Accepted:           c.improvedParent,
		ObjectiveMode:      objectiveName(r.cfg.ObjectiveMode),
		GainPct:            round3(c.gainPct),
		ParentGainPct:      round3(c.parentDeltaPct),
		NRegs:              c.rep.NRegs,
		NSpills:            c.rep.NSpills,
		SharedBytes:        c.rep.SharedBytes,
		OccupancyCliff:     c.rep.OccupancyCliff,
		CornerChecksPassed: c.rep.CornerChecksPassed,
		Stage:              c.rep.StageReached,
		Reason:             c.rep.Reason,
		Diagnostic:         clipMiddle(c.diagTrace, 3000),
		MicroFailure:       c.rep.MicroFailure,
	}
	retryable := c.verdict == "NOISY" || c.verdict == "CHECK_MEASUREMENT"
	isZeroGPUT0 := false
	switch {
	case c.verdict != "":
		line, _, _ := strings.Cut(r.lastCandidateEvidence, "\nprofile: ")
		out.Evidence, out.Profile = clipMiddle(line, 2500), clipMiddle(r.lastProfile, 2500)
		if c.rep.StageReached == "T0" || c.verdict == "REJECTED_T0" {
			isZeroGPUT0 = true
		}
	case c.evalStart.IsZero():
		out.Verdict, out.Stage = "REJECTED_BY_EDIT_RULES", "T0"
		isZeroGPUT0 = true
		if len(s.EvidenceRefs) > 0 {
			r.appendAttribution(ctx, AttributionRecord{
				Kind:         "screen",
				StepID:       s.ID,
				Iteration:    int(s.Seq),
				ParentID:     parentID,
				MechanismTag: fam,
				Hypothesis:   s.Hypothesis,
				EvidenceRefs: s.EvidenceRefs,
				Verdict:      out.Verdict,
				Valid:        false,
			})
		}
	default: // the funnel failed without blaming the environment, for example a candidate that hangs
		out.Verdict, retryable = "EVALUATION_ERROR", true
	}
	if out.Accepted {
		// c.verdict is the worst case. An accepted kernel gained in total, and its cases carry their own verdicts.
		out.Verdict, retryable = "GAIN", false
	}
	if (out.Verdict == "NOISY" || out.Verdict == "CHECK_MEASUREMENT") && strings.TrimSpace(out.Reason) == "" {
		if mr := summarizeMeasurementReasons(c.rep.Verdicts); mr != "" {
			out.Reason = mr
			if strings.TrimSpace(out.Diagnostic) == "" {
				out.Diagnostic = mr
			}
		}
	}
	var logSpSum, logCandSum float64
	var spCnt, candCnt int
	var parentLats map[int]float64
	if p := r.arch.byID[parentID]; p != nil {
		parentLats = p.CaseLatenciesUs
	}
	for _, cid := range r.cfg.Cases {
		v, ok := c.caseVerds[cid]
		if !ok {
			continue
		}
		co := CaseOutcome{
			Case:        cid,
			Verdict:     v,
			BaselineUs:  round3(c.caseBases[cid]),
			CandidateUs: round3(c.caseLats[cid]),
			GPUEventUs:  round3(c.caseLats[cid]),
		}
		if c.caseLats[cid] > 0 {
			logCandSum += math.Log(c.caseLats[cid])
			candCnt++
		}
		if co.BaselineUs > 0 && co.CandidateUs > 0 {
			co.GainPct = round3(100 * (1 - co.CandidateUs/co.BaselineUs))
			logSpSum += math.Log(c.caseBases[cid] / c.caseLats[cid])
			spCnt++
		}
		out.Cases = append(out.Cases, co)
	}
	if strings.TrimSpace(s.Hypothesis) != "" && len(out.Cases) > 0 {
		var wins, regs int
		for _, co := range out.Cases {
			switch co.Verdict {
			case "GAIN":
				wins++
			case "REGRESSION":
				regs++
			}
		}
		tag := "refuted"
		if out.Accepted {
			tag = "confirmed"
		} else if wins > 0 && regs > 0 {
			tag = "mixed"
		}
		out.HypothesisCheck = fmt.Sprintf("%s (parent_delta=%+.2f%%, cases_gain=%d, cases_reg=%d/%d)", tag, out.ParentGainPct, wins, regs, len(out.Cases))
	}
	if spCnt > 0 {
		out.GeomeanSpeedup = round3(math.Exp(logSpSum / float64(spCnt)))
	}
	if candCnt > 0 {
		out.GPUEventUs = round3(math.Exp(logCandSum / float64(candCnt)))
	}
	if len(c.caseLats) > 0 && len(c.caseBases) > 0 {
		buckets, wsol, _ := ComputeBucketPerf(r.cfg.Cases, c.caseBases, parentLats, c.caseLats, r.solFloorsUs(), r.cfg.CaseWeights)
		if len(buckets) > 0 {
			out.Buckets = buckets
			out.WeightedSOL = wsol
			out.WeightedSOLPct = math.Round(wsol*10000) / 100
			var physSum float64
			var physCnt int
			for _, bp := range buckets {
				if bp.PhysicalRooflinePct > 0 {
					physSum += bp.PhysicalRooflinePct * float64(len(bp.Cases))
					physCnt += len(bp.Cases)
				}
			}
			launchFloor := 14.0
			if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.LaunchFloorUs != nil && *r.cfg.ArchSpec.LaunchFloorUs > 0 {
				launchFloor = *r.cfg.ArchSpec.LaunchFloorUs
			}
			if physCnt > 0 {
				out.PhysicalRooflinePct = math.Round((physSum/float64(physCnt))*100) / 100
				if out.PhysicalRooflinePct < 5.0 && (out.GPUEventUs == 0 || out.GPUEventUs <= math.Max(120.0, 6.0*launchFloor)) {
					out.LaunchBound = true
				}
			} else if out.GPUEventUs > 0 && out.GPUEventUs < 3.0*launchFloor {
				out.LaunchBound = true
			}
		}
	}
	if cand := r.arch.byID[s.ID]; cand != nil {
		out.AnomalyAudit, out.LibEffPct, out.RooflineRho = cand.AnomalyAudit, cand.LibEffPct, cand.RooflineRho
	}
	so, err := outcomeJSON(store.SubmissionDone, retryable, start, out)
	if isZeroGPUT0 {
		so.ZeroGPUT0 = true
		so.GPUMillis = 0
	}
	return so, err
}

func summarizeMeasurementReasons(verdicts []verify.VerdictResult) string {
	seen := make(map[string]bool)
	var picked []string
	for _, vr := range verdicts {
		if vr.Verdict != "NOISY" && vr.Verdict != "CHECK_MEASUREMENT" {
			continue
		}
		for _, raw := range vr.Reasons {
			r := strings.TrimSpace(raw)
			if r == "" || strings.HasPrefix(r, "FWER Bonferroni") {
				continue
			}
			// Collapse slot indices like "control env[0]: " / "candidate env[3]: " to keep diagnostics concise.
			norm := r
			if idx := strings.Index(norm, "]: "); idx > 0 {
				if lb := strings.LastIndex(norm[:idx], "["); lb > 0 {
					norm = norm[:lb] + norm[idx+1:]
				}
			}
			if !seen[norm] {
				seen[norm] = true
				picked = append(picked, fmt.Sprintf("case %v: %s", vr.Case, norm))
				if len(picked) >= 3 {
					return strings.Join(picked, "; ")
				}
			}
		}
	}
	return strings.Join(picked, "; ")
}

// scoredTwin names the baseline or the scored submission that already holds this code. A result that may be
// repeated, for example NOISY, does not count, and neither does one that the ledger refused.
func (r *optimizeRun) scoredTwin(ctx context.Context, s store.Submission, path, src string) (string, error) {
	hash := patch.CanonicalCodeHash
	if r.cfg.SkipT0 {
		hash = hashContent // a synthetic adapter may read its settings from comments
	}
	want := hash(src)
	if hash(string(r.ctrlRaw)) == want {
		return "root", nil
	}
	done, err := r.cfg.Store.ListSubmissions(ctx, r.campaignID, store.SubmissionDone)
	if err != nil {
		return "", err
	}
	for _, d := range done {
		if d.Purpose != campaign.PurposeScore || d.Retryable {
			continue
		}
		b, err := os.ReadFile(filepath.Join(filepath.Dir(path), d.SourceSHA256+d.SourceExt))
		if err != nil {
			return "", fmt.Errorf("source of submission %s: %w", d.ID, err)
		}
		if hash(string(b)) == want {
			return d.ID, nil
		}
	}
	return "", nil
}

// evalQuick is the short check. It leaves no trace in the archive or the memory.
func (r *optimizeRun) evalQuick(ctx context.Context, src string, cases []int) (store.SubmissionOutcome, error) {
	start := time.Now()
	if rejected := r.rejectDraft(src); rejected != nil {
		so, err := outcomeJSON(store.SubmissionDone, false, start, rejected)
		so.ZeroGPUT0 = true
		so.GPUMillis = 0
		return so, err
	}
	r.loadBaselineProfile(ctx, true)
	draft, err := r.writeToolDraft(src)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	var rep map[string]any
	err = r.withDevice(ctx, func(lctx context.Context) error {
		rep, err = r.measureDraft(lctx, draft, src, cases)
		return err
	})
	switch {
	case stopsRun(ctx, err):
		return store.SubmissionOutcome{}, err
	case err != nil:
		return outcomeJSON(store.SubmissionDone, true, start, map[string]any{
			"passed": false, "verdict": "EVALUATION_ERROR", "errors": []string{clipMiddle(err.Error(), 2000)},
		})
	case rep["verdict"] == "PASS_UNTIMED":
		return store.SubmissionOutcome{}, fmt.Errorf("%w: the baseline has no timing on cases %v", adapter.ErrInfra, cases)
	}
	// One pair of samples is a hint, so the agent may ask again.
	return outcomeJSON(store.SubmissionDone, rep["passed"] == true, start, rep)
}

// withDevice runs fn under the unified scheduler (slot lock, probe preflight, and scheduler_jobs receipt)
// plus the OS-level GPU file lock, repeating while transient environment faults occur.
func (r *optimizeRun) withDevice(ctx context.Context, fn func(context.Context) error) error {
	return retryInfra(ctx, func() error {
		execLocked := func(sctx context.Context) error {
			lctx, unlock, err := adapter.LockDevice(sctx, r.defaultDev)
			if err != nil {
				return fmt.Errorf("%w: GPU lock: %w", adapter.ErrInfra, err)
			}
			defer unlock()
			return fn(lctx)
		}
		if r.sched == nil {
			return execLocked(ctx)
		}
		r.gpuJobSeq++
		jobID := fmt.Sprintf("%s-gpu-%d", nonEmpty(r.activeSubID, nonEmpty(r.campaignID, "opt")), r.gpuJobSeq)
		_, err := r.sched.Submit(ctx, scheduler.WorkItem{
			ID:         jobID,
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceGPU,
			Slot:       fmt.Sprintf("slot-%d", r.defaultDev),
			Preflight:  r.preflightIDs,
			Execute:    execLocked,
		})
		if err != nil && strings.Contains(err.Error(), "preflight probe") {
			err = hostGuardFault(err)
		}
		return err
	})
}

// evalConfirm runs the same champion re-test as RunOptimize. It leaves the saved archive alone: applyLedger
// reads the re-test from the ledger, so a refused or interrupted one leaves no trace.
func (r *optimizeRun) evalConfirm(ctx context.Context) (store.SubmissionOutcome, error) {
	start := time.Now()
	if err := r.confirmChampion(ctx); err != nil {
		return store.SubmissionOutcome{}, err
	}
	out := ConfirmOutcome{Verdict: "NOT_CONFIRMED", Ablation: r.finalAblation}
	if out.Ablation == nil {
		out.Ablation = &FinalAblation{Skipped: "the re-tested candidate was not accepted when it was scored"}
	} else if v := r.arch.byID[out.Ablation.Candidate+dropoutSuffix]; v != nil && v.Confirmed != nil && !*v.Confirmed {
		out.Ablation.Removed = 0
		out.Ablation.Undone = "the pruned kernel failed the re-test, so the original was re-tested: " + v.ConfirmReason
	}
	for _, c := range r.arch.All {
		if c.Confirmed == nil {
			continue
		}
		t := RetestedCandidate{ID: c.ID, PrunedFrom: prunedFrom(c.ID), Confirmed: *c.Confirmed, GainPct: round3(c.confirmedGainPct()), Reason: c.ConfirmReason, Evidence: c.ConfirmEvidence}
		if t.PrunedFrom != "" && t.Confirmed {
			// The variant was written during a re-test. Keep it with the submitted sources, under its hash.
			b, err := os.ReadFile(c.SourcePath)
			if err != nil {
				return store.SubmissionOutcome{}, err
			}
			kept := r.keptSourcePath(c.SourceHash, filepath.Ext(c.SourcePath))
			if err := writeVerified(kept, b, c.SourceHash); err != nil {
				return store.SubmissionOutcome{}, err
			}
			if r.cfg.Store != nil && r.campaignID != "" {
				settleCtx := context.WithoutCancel(ctx)
				_ = r.cfg.Store.PutCampaignSource(settleCtx, store.CampaignSource{
					CampaignID: r.campaignID, SHA256: c.SourceHash, Ext: filepath.Ext(c.SourcePath),
					Role: "confirm_pruned", Content: string(b),
				})
				_ = r.cfg.Store.SetSubmissionPrunedSource(settleCtx, t.PrunedFrom, c.SourceHash)
				if absKept, aerr := filepath.Abs(kept); aerr == nil {
					_, _ = r.cfg.Store.RecordSealedManifest(settleCtx, r.campaignID, "/", []string{strings.TrimPrefix(filepath.Clean(absKept), "/")})
				}
			}
			t.SourceSHA, c.SourcePath = c.SourceHash, kept
		}
		out.Retested = append(out.Retested, t)
	}
	if best := r.arch.BestConfirmed(); best != nil && best.ID != "root" {
		out.Verdict, out.Champion, out.SourceSHA, out.SourcePath = "CONFIRMED", best.ID, best.SourceHash, best.SourcePath
		out.GainPct, out.InLoopPct = round3(best.confirmedGainPct()), round3(best.SpeedupPct)
		out.PrunedFrom = prunedFrom(best.ID)
		out.Evidence = best.ConfirmEvidence
	}
	return outcomeJSON(store.SubmissionDone, false, start, out)
}

// loadLedgerSanitizedArchive loads state.json and filters/augments it against the authoritative SQLite ledger
// so unaccepted nodes, confirm-demoted candidates, and confirmed pruned variants are always consistent.
func loadLedgerSanitizedArchive(ctx context.Context, o *openCampaign) (*Archive, error) {
	if o == nil {
		return nil, errors.New("nil campaign")
	}
	if o.DB != nil {
		if err := commitPendingState(ctx, o.DB, filepath.Join(o.Dir, "state.json")); err != nil {
			return nil, err
		}
	}
	arch, err := LoadArchive(filepath.Join(o.Dir, "state.json"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	if arch == nil || o.DB == nil {
		return arch, nil
	}
	done, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
	if err != nil {
		return nil, err
	}
	vouched := make(map[string]bool, len(done))
	retests := make(map[string]RetestedCandidate)
	for _, s := range done {
		vouched[s.ID] = true
		if s.Purpose != store.PurposeConfirm {
			continue
		}
		var out ConfirmOutcome
		if err := json.Unmarshal([]byte(s.ResultJSON), &out); err != nil {
			return nil, fmt.Errorf("submission %s has an unreadable result: %w", s.ID, err)
		}
		for _, t := range out.Retested {
			retests[t.ID] = t
		}
		for _, t := range out.Retested {
			if _, own := retests[t.PrunedFrom]; t.PrunedFrom != "" && t.Confirmed && !own {
				retests[t.PrunedFrom] = RetestedCandidate{ID: t.PrunedFrom, Reason: "replaced by its pruned variant " + t.ID}
			}
		}
	}
	for _, t := range retests {
		if t.PrunedFrom == "" || !t.Confirmed || !vouched[t.PrunedFrom] {
			continue
		}
		orig := arch.byID[t.PrunedFrom]
		if orig != nil && arch.byID[t.ID] == nil {
			v := *orig
			v.ID, v.SourceHash, v.Valid, v.EpisodeID, v.StaleSource = t.ID, t.SourceSHA, true, "", ""
			v.SourcePath = o.SourcePath(t.SourceSHA, filepath.Ext(orig.SourcePath))
			if _, serr := os.Stat(v.SourcePath); serr == nil {
				arch.All = append(arch.All, &v)
				arch.byID[v.ID] = &v
				vouched[t.ID] = true
			}
		}
	}
	for _, c := range arch.All {
		if c.ID != "root" && !vouched[c.ID] {
			c.StaleSource = "the ledger has no accepted result for it"
			c.Valid, c.Staged, c.Confirmed, c.CaseVerdicts = false, false, nil, nil
			continue
		}
		if t, ok := retests[c.ID]; ok {
			c.Confirmed, c.ConfirmGainPct, c.ConfirmReason, c.ConfirmEvidence = &t.Confirmed, &t.GainPct, t.Reason, t.Evidence
			if t.Confirmed && !c.Valid {
				c.Verdict, c.SpeedupPct = "GAIN", t.GainPct
			}
			c.Valid = t.Confirmed
		}
	}
	arch.rebuildDerived()
	arch.RebuildPerCaseBest()
	return arch, nil
}

// latestCompletedConfirm reads submissions in ledger sequence order. Never
// substitute an earlier successful re-test for a failed or malformed last one.
func latestCompletedConfirm(subs []store.Submission) (*ConfirmOutcome, error) {
	for i := len(subs) - 1; i >= 0; i-- {
		sub := subs[i]
		if sub.Purpose != store.PurposeConfirm || sub.State != store.SubmissionDone {
			continue
		}
		var conf ConfirmOutcome
		if err := json.Unmarshal([]byte(sub.ResultJSON), &conf); err != nil {
			return nil, fmt.Errorf("submission %s has an unreadable result: %w", sub.ID, err)
		}
		if conf.Verdict == "" {
			return nil, fmt.Errorf("submission %s has no re-test verdict", sub.ID)
		}
		return &conf, nil
	}
	return nil, nil
}
