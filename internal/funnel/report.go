package funnel

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type PromotionStats struct {
	Screened            int  `json:"screened"`
	CacheHits           int  `json:"cache_hits"`
	CacheMisses         int  `json:"cache_misses"`
	T0Rejected          int  `json:"t0_rejected"`
	T1MicroRejected     int  `json:"t1_micro_rejected,omitempty"`
	T1Incorrect         int  `json:"t1_incorrect"`
	T1EarlyStopped      int  `json:"t1_early_stopped"`
	T1MultiBatches      int  `json:"t1_multi_batches,omitempty"`
	T1RegressionPruned  int  `json:"t1_regression_pruned,omitempty"`
	T2Promoted          int  `json:"t2_promoted"`
	T2ProcsExecuted     int  `json:"t2_procs_executed,omitempty"`
	T2ProcsSaved        int  `json:"t2_procs_saved,omitempty"`
	T2AdaptiveEscalated bool `json:"t2_adaptive_escalated,omitempty"`
	AuditPromoted       int  `json:"audit_promoted"`
	AuditFalseNegatives int  `json:"audit_false_negatives"`
}

type CompileImpactRow struct {
	Case               int     `json:"case"`
	Status             string  `json:"status"` // CHANGED | UNCHANGED | MISSING_SIGNATURE | BUILD_OR_CHECK_FAILED
	ControlNativeSig   *string `json:"control_native_signature,omitempty"`
	CandidateNativeSig *string `json:"candidate_native_signature,omitempty"`
	ControlCorrect     bool    `json:"control_correct"`
	CandidateCorrect   bool    `json:"candidate_correct"`
}

type ScreenReport struct {
	StageReached        string                         `json:"stage_reached"` // T0 | COMPILE_ONLY | T1 | T2
	Passed              bool                           `json:"passed"`
	T0Lint              *verify.LintReport             `json:"t0_lint,omitempty"`
	CompileImpact       []CompileImpactRow             `json:"compile_impact,omitempty"`
	T1Summary           []T1CaseResult                 `json:"t1_summary,omitempty"`
	T1StoppedAt         *int                           `json:"t1_stopped_at,omitempty"`
	T2Rows              []map[string]any               `json:"t2_rows,omitempty"`
	Verdicts            []verify.VerdictResult         `json:"verdicts,omitempty"`
	VerdictMarkdownPath string                         `json:"verdict_markdown_path,omitempty"`
	ByteFloorReports    map[int]verify.ByteFloorResult `json:"byte_floor_reports,omitempty"`
	RooflineReports     map[int]verify.RooflineResult  `json:"roofline_reports,omitempty"`
	PhysicsCheckStatus  string                         `json:"physics_check_status,omitempty"` // skipped_no_spec | passed | failed
	PtxasReport         *verify.PtxasReport            `json:"ptxas_report,omitempty"`
	SanitizerReport     *verify.SanitizerReport        `json:"sanitizer_report,omitempty"`
	CompilerDiag        *verify.CompilerDiagReport     `json:"compiler_diag,omitempty"`
	ResourceDiff        *verify.ResourceDiffReport     `json:"resource_diff,omitempty"`
	ISAGate             *ISAGateReport                 `json:"isa_gate,omitempty"`
	NumericalDiag       *verify.NumericalDiagReport    `json:"numerical_diag,omitempty"`
	DiagnosticTrace     string                         `json:"diagnostic_trace,omitempty"`
	MicroFailure        *harness.MicroEvalReport       `json:"micro_failure,omitempty"`
	ContractWarning     string                         `json:"contract_warning,omitempty"`
	ErrorStage          string                         `json:"error_stage,omitempty"`
	UQResetTriggered    bool                           `json:"uq_reset_triggered,omitempty"`
	PromotionStats      PromotionStats                 `json:"promotion_stats"`
	AdapterCalls        int                            `json:"adapter_calls"`
	DriftAlarmed        bool                           `json:"drift_alarmed,omitempty"`
	EpisodeRecorded     string                         `json:"episode_recorded,omitempty"`
	EpisodeError        string                         `json:"episode_error,omitempty"`
	Reason              string                         `json:"reason,omitempty"`
	Aggregate           *Aggregate                     `json:"aggregate,omitempty"`
	OracleAudits        map[int]OracleAuditResult      `json:"oracle_audits,omitempty"`
	T1FailedCase        *int                           `json:"t1_failed_case,omitempty"` // first case with a wrong result
	ReusedFrom          string                         `json:"reused_from,omitempty"`    // earlier screen of the same native binary
	RecordingError      string                         `json:"recording_error,omitempty"`
	NRegs               *int                           `json:"n_regs,omitempty"`
	NSpills             *int                           `json:"n_spills,omitempty"`
	SharedBytes         *int64                         `json:"shared_bytes,omitempty"`
	OccupancyCliff      string                         `json:"occupancy_cliff,omitempty"`
	RetestEvidence      *RetestEvidence                `json:"retest_evidence,omitempty"` // of a confirmation run that reached T2
	CornerChecksPassed  *bool                          `json:"corner_checks_passed,omitempty"`
	PreLockCPUMillis    int64                          `json:"pre_lock_cpu_ms,omitempty"`
}

type T1CaseResult struct {
	Case         int     `json:"case"`
	ControlUs    float64 `json:"control_us"`
	CandidateUs  float64 `json:"candidate_us"`
	ControlCache bool    `json:"control_cache_hit"`
	Correct      bool    `json:"correct"`
	LogSpeedup   float64 `json:"log_speedup"`
}
