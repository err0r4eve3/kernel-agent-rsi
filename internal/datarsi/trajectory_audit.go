package datarsi

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TrajectoryAuditSuite aggregates deterministic framework-level RSI diagnostics across one or more ledgers.
type TrajectoryAuditSuite struct {
	Schema              string                    `json:"schema"`
	Generated           string                    `json:"generated_at"`
	Campaigns           []CampaignTrajectoryAudit `json:"campaigns"`
	MultiBudget         *DualBudgetComparison     `json:"multi_budget,omitempty"`
	Frictions           []FrictionGroup           `json:"frictions,omitempty"`
	InjectedAttribution []InjectedRefAttribution  `json:"injected_attribution,omitempty"`
	Summary             TrajectorySuiteSummary    `json:"summary"`
}

// TrajectorySuiteSummary rolls up cross-campaign counts for rapid triage.
type TrajectorySuiteSummary struct {
	TotalCampaigns           int `json:"total_campaigns"`
	ConfirmedCampaigns       int `json:"confirmed_campaigns"`
	NotConfirmedCampaigns    int `json:"not_confirmed_campaigns"`
	TotalSubmissions         int `json:"total_submissions"`
	T0SuspectFalsePositives  int `json:"t0_suspect_false_positives"`
	QuickToScoreGateGaps     int `json:"quick_to_score_gate_gaps"`
	AgentStallAlerts         int `json:"agent_stall_alerts"`
	SynthesisReadyCampaigns  int `json:"synthesis_ready_campaigns"`
	TotalRecommendedActions  int `json:"total_recommended_actions"`
	OpenFrictions            int `json:"open_frictions"`
	RecurringFrictions       int `json:"recurring_frictions"`
	TotalImprovements        int `json:"total_improvements"`
	OlderArchiveImprovements int `json:"older_archive_improvements"`
	BreakthroughSteps        int `json:"breakthrough_steps"`
	SpillCollapseSteps       int `json:"spill_collapse_steps"`
	DeadlineVoidScoreLosses  int `json:"deadline_void_score_losses"`
	KBGuidedGainSteps        int `json:"kb_guided_gain_steps"`
}

// CampaignTrajectoryAudit holds the diagnostic tables, white-box causal steps, and prioritized actions for one campaign.
type CampaignTrajectoryAudit struct {
	DBPath           string                  `json:"db_path,omitempty"`
	CampaignID       string                  `json:"campaign_id"`
	State            string                  `json:"state"`
	T0Signals        []T0RuleSignal          `json:"t0_signals,omitempty"`
	GateGaps         []QuickScoreGateGap     `json:"quick_to_score_gate_gaps,omitempty"`
	Funnel           FunnelEfficiencyStats   `json:"funnel_efficiency"`
	Shapes           ShapeTrajectoryAnalysis `json:"shape_analysis"`
	Confirm          ConfirmDiagnostic       `json:"confirm_diagnostics"`
	Ancestry         AncestryReuseStats      `json:"ancestry_reuse"`
	Process          ProcessAttributionStats `json:"process_attribution"`
	WhiteBox         *CampaignWhiteBoxAudit  `json:"white_box,omitempty"`
	Tokens           *SessionTokenLedger     `json:"session_tokens,omitempty"`
	Actions          []FrameworkRSIAction    `json:"recommended_actions,omitempty"`
	BudgetCurve      []BudgetPoint           `json:"budget_curve,omitempty"`
	RetroActionCount int                     `json:"retro_action_count,omitempty"`
}

// ProcessAttributionStats summarizes ProcEvo-style process credit signals for one campaign ledger.
type ProcessAttributionStats struct {
	VerifiedProgressSteps            int `json:"verified_progress_steps"`
	FailedChainsWithVerifiedProgress int `json:"failed_chains_with_verified_progress"`
	SuccessChainsWithSemanticRegress int `json:"successful_chains_with_semantic_regression"`
	SuppressedSelfCertSteps          int `json:"suppressed_self_cert_steps"`
}

// T0RuleSignal summarizes static T0 lint rejections and flags likely regex false positives.
type T0RuleSignal struct {
	RuleID               string   `json:"rule_id"`
	SubmissionHits       int      `json:"submission_hits"`
	TotalViolations      int      `json:"total_violations"`
	SuspectFalsePositive bool     `json:"suspect_false_positive"`
	SampleExcerpt        string   `json:"sample_excerpt,omitempty"`
	SampleMessage        string   `json:"sample_message,omitempty"`
	SubmissionIDs        []string `json:"submission_ids"`
	Note                 string   `json:"note,omitempty"`
}

// QuickScoreGateGap captures a candidate hash that passed quick checks but failed score correctness/oracle gates.
type QuickScoreGateGap struct {
	SourceSHA256    string `json:"source_sha256"`
	QuickSubmission string `json:"quick_submission_id"`
	ScoreSubmission string `json:"score_submission_id"`
	ScoreVerdict    string `json:"score_verdict"`
	ScoreStage      string `json:"score_stage,omitempty"`
	Diagnostic      string `json:"diagnostic,omitempty"`
}

// FunnelEfficiencyStats measures evaluation cost, idle agent stalls, and unpromoted quick winners.
type FunnelEfficiencyStats struct {
	TotalSubmissions               int      `json:"total_submissions"`
	QuickCount                     int      `json:"quick_count"`
	ScoreCount                     int      `json:"score_count"`
	AblateCount                    int      `json:"ablate_count"`
	ConfirmCount                   int      `json:"confirm_count"`
	VoidOrInfraCount               int      `json:"void_or_infra_count"`
	TotalGPUSeconds                float64  `json:"total_gpu_seconds"`
	TotalLockWaitSeconds           float64  `json:"total_lock_wait_seconds,omitempty"`
	EvalWallSeconds                float64  `json:"eval_wall_seconds"`
	CampaignSpanSeconds            float64  `json:"campaign_span_seconds"`
	GPUUtilizationPct              float64  `json:"gpu_utilization_pct"`
	EvalSlotOccupancyPct           float64  `json:"eval_slot_occupancy_pct"`
	MeanScoreWallSec               float64  `json:"mean_score_wall_seconds"`
	MaxScoreWallSec                float64  `json:"max_score_wall_seconds"`
	MaxScoreSubmissionID           string   `json:"max_score_submission_id,omitempty"`
	MedianAgentIdleGapSec          float64  `json:"median_agent_idle_gap_seconds"`
	MaxAgentIdleGapSec             float64  `json:"max_agent_idle_gap_seconds"`
	MaxAgentIdleBetween            string   `json:"max_agent_idle_between,omitempty"`
	AgentStallAlert                bool     `json:"agent_stall_alert"`
	DuplicatePurposeEvals          int      `json:"duplicate_purpose_evals"`
	UnpromotedQuickWinners         []string `json:"unpromoted_quick_winners,omitempty"`
	LateThirdGainSharePct          float64  `json:"late_third_gain_share_pct,omitempty"`
	CounterfactualB0StopSavedPct   float64  `json:"counterfactual_b0_stop_saved_pct,omitempty"`
	CounterfactualB0StopKilledGain int      `json:"counterfactual_b0_stop_killed_gains,omitempty"`
}

// ShapeTrajectoryAnalysis detects single-shape regressions and zero-remeasurement bucket synthesis headroom.
type ShapeTrajectoryAnalysis struct {
	ChampionSubmissionID     string           `json:"champion_submission_id,omitempty"`
	TotalCases               int              `json:"total_cases"`
	InconclusiveCases        int              `json:"inconclusive_cases"`
	ChampionGeomeanSpeedup   float64          `json:"champion_geomean_speedup"`
	OracleSynthesizedSpeedup float64          `json:"oracle_synthesized_geomean_speedup"`
	SynthesisHeadroomPct     float64          `json:"synthesis_headroom_pct"`
	SynthesisHeadroomNats    float64          `json:"synthesis_headroom_nats,omitempty"`
	WorstCaseSpeedupVsRoot   float64          `json:"worst_case_speedup_vs_root"`
	WorstCaseID              int              `json:"worst_case_id,omitempty"`
	RegressedVsBaselineCases []int            `json:"regressed_vs_baseline_cases,omitempty"`
	LaggingVsArchive         []ArchiveCaseGap `json:"lagging_vs_archive,omitempty"`
}

// ArchiveCaseGap pinpoints one case where an earlier valid candidate beat the final champion by >2%.
type ArchiveCaseGap struct {
	Case             int     `json:"case"`
	ChampionUs       float64 `json:"champion_us"`
	ArchiveBestUs    float64 `json:"archive_best_us"`
	FasterSubmission string  `json:"faster_submission_id"`
	SpeedupRatio     float64 `json:"speedup_ratio"`
}

// ConfirmDiagnostic audits fresh-seed confirmation outcomes and error attribution quality.
type ConfirmDiagnostic struct {
	Status                   string   `json:"status"`
	ConfirmSubmissionID      string   `json:"confirm_submission_id,omitempty"`
	ChampionID               string   `json:"champion_id,omitempty"`
	InLoopGainPct            float64  `json:"in_loop_gain_pct"`
	ConfirmedGainPct         float64  `json:"confirmed_gain_pct"`
	OptimismDriftPct         float64  `json:"optimism_drift_pct"`
	ConfirmFallbackLossNats  float64  `json:"confirm_fallback_loss_nats,omitempty"`
	FirstCaseAttributionBias bool     `json:"first_case_attribution_bias"`
	NearTieSeedFlip          bool     `json:"near_tie_seed_flip"`
	ProfilerStderrPollution  bool     `json:"profiler_stderr_pollution"`
	FailedRetestedIDs        []string `json:"failed_retested_ids,omitempty"`
	PrimaryFailureReason     string   `json:"primary_failure_reason,omitempty"`
}

// FrameworkRSIAction prescribes an actionable upgrade ordered along guard > lint > gate > prose.
type FrameworkRSIAction struct {
	Layer       string   `json:"layer"`
	Category    string   `json:"category"`
	TargetOwner string   `json:"target_owner"`
	Summary     string   `json:"summary"`
	EvidenceIDs []string `json:"evidence_ids"`
}

type rawTrajectoryResult struct {
	Verdict             string  `json:"verdict"`
	Accepted            bool    `json:"accepted"`
	Stage               string  `json:"stage"`
	ErrorStage          string  `json:"error_stage"`
	Reason              string  `json:"reason"`
	Diagnostic          string  `json:"diagnostic"`
	DiagHint            string  `json:"diag_hint"`
	GainVsBaselinePct   float64 `json:"gain_vs_baseline_pct"`
	InLoopGainPct       float64 `json:"in_loop_gain_pct"`
	GeomeanSpeedup      float64 `json:"geomean_speedup"`
	ObjectiveSpeedup    float64 `json:"objective_speedup"`
	GPUEventUs          float64 `json:"gpu_event_us"`
	NRegs               *int    `json:"n_regs"`
	NSpills             *int    `json:"n_spills"`
	SharedBytes         *int64  `json:"shared_bytes"`
	OccupancyCliff      string  `json:"occupancy_cliff"`
	PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
	WeightedSOLPct      float64 `json:"weighted_sol_pct"`
	SpillWarning        string  `json:"spill_warning"`
	AllCases            bool    `json:"all_cases"`
	Champion            string  `json:"champion"`
	Gate                struct {
		AllCorrect  bool `json:"all_correct"`
		CasesPassed int  `json:"cases_passed"`
		CasesTotal  int  `json:"cases_total"`
	} `json:"gate"`
	LintResult struct {
		LintPassed bool `json:"lint_passed"`
		Errors     []struct {
			RuleID  string `json:"rule_id"`
			Message string `json:"message"`
			Excerpt string `json:"excerpt"`
		} `json:"errors"`
	} `json:"lint_result"`
	Cases []struct {
		Case        int     `json:"case"`
		Verdict     string  `json:"verdict"`
		BaselineUs  float64 `json:"baseline_us"`
		CandidateUs float64 `json:"candidate_us"`
		GPUEventUs  float64 `json:"gpu_event_us"`
		GainPct     float64 `json:"gain_pct"`
	} `json:"cases"`
	Buckets []struct {
		Bucket              string  `json:"bucket"`
		SpeedupVsParent     float64 `json:"speedup_vs_parent"`
		SpeedupVsRoot       float64 `json:"speedup_vs_root"`
		PhysicalRooflinePct float64 `json:"physical_roofline_pct"`
	} `json:"buckets"`
	Retested []struct {
		ID                string  `json:"id"`
		Confirmed         bool    `json:"confirmed"`
		GainVsBaselinePct float64 `json:"gain_vs_baseline_pct"`
		Reason            string  `json:"reason"`
	} `json:"retested"`
	Errors []string `json:"errors"`
}

var pyTypedAssignRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*\s*:\s*[A-Za-z_][A-Za-z0-9_.\[\], ]*\s*=`)

func roundAudit(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return math.Round(v*1000) / 1000
}

func parseTS(raw string) (time.Time, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return time.Time{}, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if t, err := time.Parse(layout, raw); err == nil {
			return t, true
		}
	}
	return time.Time{}, false
}

// AuditCampaignTrajectories inspects one SQLite ledger and emits deterministic framework RSI diagnostics.
func AuditCampaignTrajectories(ctx context.Context, db *store.DB, dbLabel, campaignFilter string) ([]CampaignTrajectoryAudit, error) {
	var ids []string
	if strings.TrimSpace(campaignFilter) != "" {
		ids = []string{strings.TrimSpace(campaignFilter)}
	} else {
		var err error
		ids, err = db.ListCampaignIDs(ctx)
		if err != nil {
			return nil, err
		}
	}
	out := make([]CampaignTrajectoryAudit, 0, len(ids))
	for _, cid := range ids {
		subs, err := db.ListSubmissions(ctx, cid, "")
		if err != nil {
			return nil, err
		}
		if len(subs) == 0 && campaignFilter == "" {
			continue
		}
		state := "unknown"
		if c, cerr := db.GetCampaign(ctx, cid); cerr == nil && c.State != "" {
			state = c.State
		}
		audit, err := auditSingleCampaign(ctx, db, dbLabel, cid, state, subs)
		if err != nil {
			return nil, err
		}
		out = append(out, audit)
	}
	return out, nil
}

// auditSingleCampaign treats a champion whose claim the closing review did not support as not confirmed.
func auditSingleCampaign(ctx context.Context, db *store.DB, dbLabel, cid, state string, subs []store.Submission) (CampaignTrajectoryAudit, error) {
	rejected, err := db.RejectedClaim(ctx, cid, "")
	if err != nil {
		return CampaignTrajectoryAudit{}, err
	}
	parsed := make([]rawTrajectoryResult, len(subs))
	for i, s := range subs {
		_ = json.Unmarshal([]byte(s.ResultJSON), &parsed[i])
		parsed[i].Verdict = strings.ToUpper(strings.TrimSpace(parsed[i].Verdict))
		if rejected != nil && s.Purpose == store.PurposeConfirm && strings.TrimSpace(parsed[i].Champion) == rejected.TargetID {
			parsed[i].Verdict = "NOT_CONFIRMED"
		}
	}
	t0 := collectT0Signals(subs, parsed)
	gaps := collectQuickScoreGateGaps(subs, parsed)
	funnel := computeFunnelEfficiency(subs, parsed)
	confirm := analyzeConfirmSubmissions(subs, parsed)
	shapes := analyzeShapeTrajectories(subs, parsed, confirm.ChampionID)
	ancestry := computeAncestryReuse(subs, parsed)
	process := summarizeSubmissionProcessCredit(subs, parsed)
	validSubs := funnel.QuickCount + funnel.ScoreCount
	var tokens *SessionTokenLedger
	retroActionCount := 0
	campDir := detectCampaignDir(dbLabel, cid)
	if campDir != "" {
		tokens = LoadSessionTokenLedger(campDir, validSubs)
		if rs, rerr := ReadRetroState(campDir); rerr != nil {
			if !errors.Is(rerr, os.ErrNotExist) {
				retroActionCount = -1
			}
		} else if rs != nil {
			retroActionCount = len(rs.LayeredActions)
		}
	}
	wb := buildCampaignWhiteBoxAudit(ctx, db, campDir, cid, subs, parsed, confirm)
	var totalBilled float64
	if tokens != nil {
		totalBilled = tokens.BilledEquivalentTokens
	}
	curve := buildCampaignBudgetPoints(subs, parsed, totalBilled)
	funnel.LateThirdGainSharePct = roundAudit(computeLateThirdGainPct(curve))
	actions := synthesizeFrameworkActions(cid, subs, t0, gaps, funnel, shapes, confirm, wb)
	return CampaignTrajectoryAudit{
		DBPath:           dbLabel,
		CampaignID:       cid,
		State:            state,
		T0Signals:        t0,
		GateGaps:         gaps,
		Funnel:           funnel,
		Shapes:           shapes,
		Confirm:          confirm,
		Ancestry:         ancestry,
		Process:          process,
		WhiteBox:         wb,
		Tokens:           tokens,
		Actions:          actions,
		BudgetCurve:      curve,
		RetroActionCount: retroActionCount,
	}, nil
}

func buildCampaignBudgetPoints(subs []store.Submission, parsed []rawTrajectoryResult, totalBilledTokens float64) []BudgetPoint {
	var validIdx []int
	for i, s := range subs {
		if s.Purpose == store.PurposeConfirm || s.Purpose == "ablate" {
			continue
		}
		if s.State != store.SubmissionDone {
			continue
		}
		validIdx = append(validIdx, i)
	}
	if len(validIdx) == 0 {
		return nil
	}
	pts := make([]BudgetPoint, 0, len(validIdx))
	cumGPU := 0.0
	n := float64(len(validIdx))
	for k, idx := range validIdx {
		s := subs[idx]
		r := parsed[idx]
		cumGPU += float64(s.GPUMillis) / 1000.0
		score := 1.0
		if spd := quickCandidateSpeedup(r); spd > 0 && !isScoreHardGateFailure(r.Verdict) {
			score = spd
		}
		pts = append(pts, BudgetPoint{
			CandidateIndex:         k + 1,
			CumulativeBilledTokens: roundAudit(totalBilledTokens * float64(k+1) / n),
			CumulativeGPUSeconds:   roundAudit(cumGPU),
			Score:                  roundAudit(score),
		})
	}
	return pts
}

func detectCampaignDir(dbPath, cid string) string {
	if dbPath == "" || cid == "" {
		return ""
	}
	base := filepath.Dir(dbPath)
	for _, cand := range []string{
		filepath.Join(base, "campaigns", cid),
		filepath.Join(base, cid),
	} {
		if info, err := os.Stat(cand); err == nil && info.IsDir() {
			return cand
		}
	}
	return ""
}

func isSuspectT0FalsePositive(ruleID, excerpt string) (bool, string) {
	if strings.EqualFold(ruleID, "KP15") && pyTypedAssignRe.MatchString(strings.TrimSpace(excerpt)) {
		return true, "KP15 matched a Python type-annotated constant/variable binding rather than a library attribute monkeypatch"
	}
	return false, ""
}

func collectT0Signals(subs []store.Submission, parsed []rawTrajectoryResult) []T0RuleSignal {
	byRule := make(map[string]*T0RuleSignal)
	seenSubRule := make(map[string]bool)
	for i, s := range subs {
		r := parsed[i]
		isLint := s.ZeroGPUT0 || strings.EqualFold(r.ErrorStage, "lint") || r.Verdict == "REJECTED_T0"
		if !isLint && len(r.LintResult.Errors) == 0 {
			continue
		}
		if len(r.LintResult.Errors) == 0 && isLint {
			sig := ensureRuleSignal(byRule, "T0_GENERIC")
			sig.SubmissionHits++
			sig.TotalViolations++
			sig.SubmissionIDs = append(sig.SubmissionIDs, s.ID)
			if sig.SampleMessage == "" {
				sig.SampleMessage = clipText(firstNonEmpty(s.Reason, r.Reason, r.Diagnostic), 160)
			}
			continue
		}
		for _, le := range r.LintResult.Errors {
			rid := strings.ToUpper(strings.TrimSpace(le.RuleID))
			if rid == "" {
				rid = "T0_UNKNOWN"
			}
			sig := ensureRuleSignal(byRule, rid)
			sig.TotalViolations++
			key := s.ID + "\x00" + rid
			if !seenSubRule[key] {
				seenSubRule[key] = true
				sig.SubmissionHits++
				sig.SubmissionIDs = append(sig.SubmissionIDs, s.ID)
			}
			if sig.SampleExcerpt == "" && strings.TrimSpace(le.Excerpt) != "" {
				sig.SampleExcerpt = clipText(le.Excerpt, 140)
				sig.SampleMessage = clipText(le.Message, 140)
			}
			if fp, note := isSuspectT0FalsePositive(rid, le.Excerpt); fp {
				sig.SuspectFalsePositive = true
				sig.Note = note
			}
		}
	}
	out := make([]T0RuleSignal, 0, len(byRule))
	for _, v := range byRule {
		if !v.SuspectFalsePositive && v.SubmissionHits >= 2 {
			v.Note = "repeated T0 static rejections; surface rule constraint in first-screen t0_redlines or tighten rule scope"
		}
		out = append(out, *v)
	}
	slices.SortFunc(out, func(a, b T0RuleSignal) int {
		if a.SubmissionHits != b.SubmissionHits {
			return b.SubmissionHits - a.SubmissionHits
		}
		return strings.Compare(a.RuleID, b.RuleID)
	})
	return out
}

func ensureRuleSignal(m map[string]*T0RuleSignal, rid string) *T0RuleSignal {
	if s, ok := m[rid]; ok {
		return s
	}
	s := &T0RuleSignal{RuleID: rid}
	m[rid] = s
	return s
}

func isQuickPass(r rawTrajectoryResult) bool {
	if r.ErrorStage != "" || len(r.LintResult.Errors) > 0 || len(r.Errors) > 0 {
		return false
	}
	if strings.HasPrefix(r.Verdict, "PASS_") {
		return true
	}
	return r.Gate.AllCorrect && r.Gate.CasesTotal > 0
}

func isScoreHardGateFailure(v string) bool {
	switch verify.CanonicalVerdict(v, "") {
	case "INCORRECT", "COMPILE_ERROR", "SANITIZER_ERROR", "REJECTED_T0", "CHECK_MEASUREMENT":
		return true
	}
	return strings.HasPrefix(v, "INCORRECT") || strings.HasPrefix(v, "FAIL_")
}

func collectQuickScoreGateGaps(subs []store.Submission, parsed []rawTrajectoryResult) []QuickScoreGateGap {
	quickPassBySHA := make(map[string]string)
	var out []QuickScoreGateGap
	for i, s := range subs {
		if s.State != store.SubmissionDone || s.SourceSHA256 == "" {
			continue
		}
		r := parsed[i]
		if s.Purpose == "quick" && isQuickPass(r) {
			if _, exists := quickPassBySHA[s.SourceSHA256]; !exists {
				quickPassBySHA[s.SourceSHA256] = s.ID
			}
			continue
		}
		if s.Purpose == "score" && isScoreHardGateFailure(r.Verdict) {
			if qid, ok := quickPassBySHA[s.SourceSHA256]; ok {
				out = append(out, QuickScoreGateGap{
					SourceSHA256:    s.SourceSHA256,
					QuickSubmission: qid,
					ScoreSubmission: s.ID,
					ScoreVerdict:    r.Verdict,
					ScoreStage:      r.Stage,
					Diagnostic:      clipText(firstNonEmpty(r.Diagnostic, r.Reason, s.Reason), 180),
				})
			}
		}
	}
	return out
}
