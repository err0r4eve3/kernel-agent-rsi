package search

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OptimizeConfig configures the autonomous kopt search loop around the deterministic funnel.
// v0.6 adds slow-LLM features: single-turn compressed brief, surgical edits/param_overrides,
// batch proposals, async producer-consumer prefetch, bandit scheduling, in-loop multi-fidelity
// autotune, periodic RSI dream->gate->apply, checkpoint resume, and dispatch router codegen.
type OptimizeConfig struct {
	ControlPath          string                         `json:"control_path,omitempty"`
	Cases                []int                          `json:"cases,omitempty"`
	CaseFeatures         [][]float64                    `json:"case_features,omitempty"`
	CaseWorkloads        []verify.AttentionWorkloadSpec `json:"case_workloads,omitempty"`
	// CaseInfoCmd prints one line per case (shape, dtype, sparsity) for the prompt. {cases} expands to the
	// comma-separated case IDs. Without it, CaseWorkloads or CaseFeatures describe the cases.
	CaseInfoCmd          []string                       `json:"case_info_cmd,omitempty"`
	Strategy             Strategy                       `json:"strategy,omitempty"`
	BeamWidth            int                            `json:"beam_width,omitempty"`
	NumIslands           int                            `json:"num_islands,omitempty"`
	MigrationInterval    int                            `json:"migration_interval,omitempty"`
	Budget               int                            `json:"budget,omitempty"`
	WallBudgetSec        int                            `json:"wall_budget_sec,omitempty"` // soft wall-clock budget; stops new iterations early so confirmChampion completes
	BatchSize            int                            `json:"batch_size,omitempty"`
	PrefetchDepth        int                            `json:"prefetch_depth,omitempty"` // >= 1 overlaps slow LLM generation N+1 with GPU evaluation N
	MaxRepairAttempts    int                            `json:"max_repair_attempts,omitempty"`
	MaxBriefBytes        int                            `json:"max_brief_bytes,omitempty"`
	MaxSourcePromptBytes int                            `json:"max_source_prompt_bytes,omitempty"`
	DisableEarlyStop     bool                           `json:"disable_early_stop,omitempty"`
	EnableCrossover      bool                           `json:"enable_crossover,omitempty"`
	AvailableFamilies    []string                       `json:"available_families,omitempty"`
	Proposer             Proposer                       `json:"-"`
	Adapter              *adapter.Runner                `json:"-"`
	T1Resident           *adapter.ResidentWorker        `json:"-"`
	Verifier             *verify.Client                 `json:"-"`
	MemoryStore          *memory.Store                  `json:"-"`
	KBStore              *kb.Store                      `json:"-"`
	ArchSpec             *verify.ArchSpec               `json:"arch_spec,omitempty"`
	HostGuard            *adapter.HostGuardConfig       `json:"host_guard,omitempty"`
	TuneSpace            *TuneSpace                     `json:"tune_space,omitempty"`
	MultiFidelityTune    bool                           `json:"multi_fidelity_tune,omitempty"`
	PromoteTopK          int                            `json:"promote_top_k,omitempty"`
	RSIDreamInterval     int                            `json:"rsi_dream_interval,omitempty"`
	EnableAutoRouter     bool                           `json:"enable_auto_router,omitempty"`
	StateFile            string                         `json:"state_file,omitempty"`
	OutputDir            string                         `json:"output_dir,omitempty"`
	CacheFile            string                         `json:"cache_file,omitempty"`
	SkipT0               bool                           `json:"skip_t0,omitempty"`
	TimingMode           string                         `json:"timing_mode,omitempty"`
	FlushBytes           int64                          `json:"flush_bytes,omitempty"`
	PairedProcs          int                            `json:"paired_procs,omitempty"`
	PairedSamples        int                            `json:"paired_samples,omitempty"`
	Monitor              string                         `json:"monitor,omitempty"`
	DeviceIndices        []int                          `json:"devices,omitempty"`
	GPUCostPerSecUSD     float64                        `json:"gpu_cost_per_sec_usd,omitempty"`
	ProfileSummary       string                         `json:"profile_summary,omitempty"`
	// CaseWeights weights case latencies in the selection objective (default: total time).
	CaseWeights map[int]float64 `json:"case_weights,omitempty"`
	// SkipChampionConfirm disables the fresh confirmation re-test of the best candidate.
	// Off by default: with N candidates the best observed gain is biased upward (winner's
	// curse), so the champion is re-screened with new inputs and twice the paired processes.
	SkipChampionConfirm bool `json:"skip_champion_confirm,omitempty"`
	// ProfileCmd optionally profiles each correct candidate; {source} and {case} are expanded.
	// Its stdout (truncated) is fed to the next proposal brief as per-candidate evidence.
	ProfileCmd []string `json:"profile_cmd,omitempty"`
	Seed       int      `json:"seed,omitempty"`
	// LintPolicy overrides the default T0 PreflightPolicy (e.g. per-language allowances).
	LintPolicy *verify.PreflightPolicy `json:"lint_policy,omitempty"`
	// Antigravity-style Plan-Execute dual-model / dual-effort orchestration.
	OrchestratorMode        string   `json:"orchestrator_mode,omitempty"` // auto|plan-execute|pipelined|sequential
	EnablePrefixSession     *bool    `json:"enable_prefix_session,omitempty"`
	MaxSessionTurns         int      `json:"max_session_turns,omitempty"`
	Planner                 Planner  `json:"-"`
	PlanHorizon             int      `json:"plan_horizon,omitempty"`
	ReplanOnGainPct         float64  `json:"replan_on_gain_pct,omitempty"`
	ReplanAfterFailures     int      `json:"replan_after_failures,omitempty"`
	ResidentCmd             []string `json:"resident_cmd,omitempty"`
	LockKernelSignatures    bool     `json:"lock_kernel_signatures,omitempty"`
	DisableAntiTrivialGate  bool     `json:"disable_anti_trivial_gate,omitempty"`
	MaxStagingRegressionPct float64  `json:"max_staging_regression_pct,omitempty"`
	ProtectedPatterns       []string `json:"protected_patterns,omitempty"`
	ForbidWholeFile         bool     `json:"forbid_whole_file,omitempty"`
	MaxEdits                int      `json:"max_edits,omitempty"`
	MaxReplaceBytes         int      `json:"max_replace_bytes,omitempty"`

	// Unified architecture wiring (optional; zero values keep legacy behavior).
	Store              *store.DB            `json:"-"`
	CampaignID         string               `json:"campaign_id,omitempty"`
	SealRoot           string               `json:"seal_root,omitempty"`
	VerifierRulesDir   string               `json:"verifier_rules_dir,omitempty"`
	MemoryRoot         string               `json:"memory_root,omitempty"`
	DBPath             string               `json:"db_path,omitempty"`
	Scheduler          *scheduler.Scheduler `json:"-"`
	Probes             *probe.Registry      `json:"-"`
	OrchestrateClient  *gateway.LLMClient   `json:"-"`
	UseToolMicroLoop   bool                 `json:"use_tool_micro_loop,omitempty"`
	MaxToolTurns       int                  `json:"max_tool_turns,omitempty"`
	ProfilerBackend    string               `json:"profiler_backend,omitempty"`
	SearchResidentT2   bool                 `json:"search_resident_t2,omitempty"`
	ObjectiveMode      string               `json:"objective_mode,omitempty"`
	EnableDropout      bool                 `json:"enable_dropout,omitempty"`
	// dropoutHarmfulOnly keeps hunks that cost nothing measurable, compares with the baseline first, and
	// explains itself in finalAblation. Campaigns set it: a neutral hunk may guard an input no case covers.
	dropoutHarmfulOnly bool
	EnablePrefixWarmup bool                 `json:"enable_prefix_warmup,omitempty"`
	NoveltyMaxSim      float64              `json:"novelty_max_sim,omitempty"`

	// v4 Token Efficiency, Speed & Long-Horizon options (all zero-value safe).
	AutoDay0Tune            *bool   `json:"auto_day0_tune,omitempty"`
	Day0MaxTrials           int     `json:"day0_max_trials,omitempty"`
	T1PruneMaxRegressionPct float64 `json:"t1_prune_max_regression_pct,omitempty"`
	T1PruneAuditRate        float64 `json:"t1_prune_audit_rate,omitempty"`
	AdaptiveT2              bool    `json:"adaptive_t2,omitempty"`
	EnableHashlineEdits     bool    `json:"enable_hashline_edits,omitempty"`
	EnableGuidedJSON        bool    `json:"enable_guided_json,omitempty"`
	EnableLongHorizon       bool    `json:"enable_long_horizon,omitempty"`
	// v5 Survey Absorption options (all zero-value safe).
	WaveWidth               int             `json:"wave_width,omitempty"`
	LibEffBaselineUs        map[int]float64 `json:"lib_eff_baseline_us,omitempty"`
	RooflineRho             float64         `json:"roofline_rho,omitempty"`
	IRFilePath              string          `json:"ir_file_path,omitempty"`
	EnableProfileClustering bool            `json:"enable_profile_clustering,omitempty"`
	HardwareProfileID       string          `json:"hardware_profile_id,omitempty"`
	HardwareDir             string          `json:"hardware_dir,omitempty"`
	// ShortBudget switches to single-tree lineage, disables the 6-arm +100.0 cold-start
	// Bandit sweep, enables K=2 stagnation pruning, and defaults MaxRepairAttempts to 1.
	ShortBudget bool `json:"short_budget,omitempty"`
	// PromotionRule is "strict" (default) or "guardrail"; see funnel.ScreenConfig.
	PromotionRule     string  `json:"promotion_rule,omitempty"`
	GuardrailPct      float64 `json:"guardrail_pct,omitempty"`
	GuardrailMaxPairs int     `json:"guardrail_max_pairs,omitempty"`
	// ReuseResults takes the T2 result of an earlier candidate with the same native binary. The
	// champion re-test always measures.
	ReuseResults bool `json:"reuse_results,omitempty"`
	// ParallelCompile compiles the trials of a sweep in parallel before the first one is timed.
	ParallelCompile bool `json:"parallel_compile,omitempty"`
	// DdminMaxTests bounds the correctness checks that isolate the faulty part of a wrong edit (0 disables).
	DdminMaxTests int `json:"ddmin_max_tests,omitempty"`
}

// SlowLLMTelemetry tracks sample-efficiency and async overlap metrics for slow self-hosted LLMs.
type SlowLLMTelemetry struct {
	OrchestratorMode          string  `json:"orchestrator_mode,omitempty"`
	PrefixSessionActive       bool    `json:"prefix_session_active"`
	LLMCalls                  int     `json:"llm_calls"`
	FailedLLMCalls            int     `json:"failed_llm_calls"`
	PlannerCalls              int     `json:"planner_calls"`
	ExecutorCalls             int     `json:"executor_calls"`
	ReplanCount               int     `json:"replan_count"`
	ZeroLLMSteps              int     `json:"zero_llm_steps"`
	CandidatesEvaluated       int     `json:"candidates_evaluated"`
	EvaluationsPerLLMCall     float64 `json:"evaluations_per_llm_call"`
	TotalInputTokens          int     `json:"total_input_tokens"`
	TotalCachedTokens         int     `json:"total_cached_tokens"`
	UncachedInputTokens       int     `json:"uncached_input_tokens"`
	TotalOutputTokens         int     `json:"total_output_tokens"`
	TokensPerValidCandidate   float64 `json:"tokens_per_valid_candidate"`
	TotalLLMMs                int64   `json:"total_llm_ms"`
	TotalEvalMs               int64   `json:"total_eval_ms"`
	WallSec                   float64 `json:"wall_sec"`
	MeanTokensPerSec          float64 `json:"mean_tokens_per_sec"`
	PrefixCacheHitPct         float64 `json:"prefix_cache_hit_pct"`
	WarmPrefixCacheHitPct     float64 `json:"warm_prefix_cache_hit_pct"`
	ExecutorWarmCacheHitPct   float64 `json:"executor_warm_cache_hit_pct"`
	OverlapSavedMs            int64   `json:"overlap_saved_ms"`
	ZeroLLMEvals              int     `json:"zero_llm_evals"`
	CrossoverAttempts         int     `json:"crossover_attempts"`
	CrossoverWins             int     `json:"crossover_wins"`
	AutotuneTrials            int     `json:"autotune_trials"`
	PortfolioSpeedup          float64 `json:"portfolio_speedup"`
	RouterSynthesized         bool    `json:"router_synthesized"`
	RouterHeaderPath          string  `json:"router_header_path,omitempty"`
	RSIGatesPassed            int     `json:"rsi_gates_passed"`
	ChampionConfirmRuns       int     `json:"champion_confirm_runs"`
	ChampionConfirmed         bool    `json:"champion_confirmed"`
	IdenticalBinarySkips      int     `json:"identical_binary_skips"`
	ProfileRuns               int     `json:"profile_runs"`
	LockRejects               int     `json:"lock_rejects"`
	TrivialNoopRejects        int     `json:"trivial_noop_rejects"`
	StagedCandidates          int     `json:"staged_candidates"`
	StagedPromotions          int     `json:"staged_promotions"`
	UncachedTokensPerValid    float64 `json:"uncached_tokens_per_valid,omitempty"`
	TokensPerPctGain          float64 `json:"tokens_per_pct_gain,omitempty"`
	ZeroLLMEvalPct            float64 `json:"zero_llm_eval_pct,omitempty"`
	FirstTryValidPct          float64 `json:"first_try_valid_pct,omitempty"`
	T1PrunedT2Skips           int     `json:"t1_pruned_t2_skips,omitempty"`
	T2ProcsSaved              int     `json:"t2_procs_saved,omitempty"`
	EpochCompactions          int     `json:"epoch_compactions,omitempty"`
	SpeculativeCancels        int     `json:"speculative_cancels,omitempty"`
	Day0TuneTrials            int     `json:"day0_tune_trials,omitempty"`
	AutoRepairsApplied        int     `json:"auto_repairs_applied,omitempty"`
	PlateauEscapes            int     `json:"plateau_escapes,omitempty"`
	BanditWarmPriorsLoaded    int     `json:"bandit_warm_priors_loaded,omitempty"`
	SlowFastPairsSaved        int     `json:"slow_fast_pairs_saved,omitempty"`
	PlaybookBulletsApplied    int     `json:"playbook_bullets_applied,omitempty"`
	BestRooflinePct           float64 `json:"best_roofline_pct,omitempty"`
	TotalReasoningTokens      int     `json:"total_reasoning_tokens,omitempty"`
	ReasoningTokenPct         float64 `json:"reasoning_token_pct,omitempty"`
	LengthTruncations         int     `json:"length_truncations,omitempty"`
	ThinkingStarvationRetries int     `json:"thinking_starvation_retries,omitempty"`
	T0LintRejects             int     `json:"t0_lint_rejects,omitempty"`
	PatchGuardRejects         int     `json:"patch_guard_rejects,omitempty"`
	OracleRejects             int     `json:"oracle_rejects,omitempty"`
	CheckMeasurementCount     int     `json:"check_measurement_count,omitempty"`
	ParseFailures             int     `json:"parse_failures,omitempty"`
	RealKernelCandidates      int     `json:"real_kernel_candidates,omitempty"`
	BestHasDeviceKernel       bool    `json:"best_has_device_kernel,omitempty"`
	ResultReuses              int     `json:"result_reuses,omitempty"`
	PrecompiledTrials         int     `json:"precompiled_trials,omitempty"`
	PrecompileMs              int64   `json:"precompile_ms,omitempty"`
	IsolationChecks           int     `json:"isolation_checks,omitempty"`
	IsolatedFailures          int     `json:"isolated_failures,omitempty"`
	AttributionSteps          int     `json:"attribution_steps,omitempty"`
	AgentEpochResets          int     `json:"agent_epoch_resets,omitempty"`
}

// OptimizeSummary is persisted to output_dir/optimize-summary.json.
type OptimizeSummary struct {
	Strategy        Strategy          `json:"strategy"`
	IterationsRun   int               `json:"iterations_run"`
	RepairTries     int               `json:"repair_tries"`
	Duplicates      int               `json:"duplicates_skipped"`
	Best            *Candidate        `json:"best,omitempty"`
	StopReason      string            `json:"stop_reason,omitempty"` // set when the run ended early
	RecordingPath   string            `json:"recording_path,omitempty"`
	AttributionPath string            `json:"attribution_path,omitempty"`
	DropoutHunks    []HunkAttribution `json:"dropout_hunks,omitempty"`
	Portfolio       PortfolioSummary  `json:"portfolio"`
	Telemetry       SlowLLMTelemetry  `json:"telemetry"`
	GridOccupied    int               `json:"grid_occupied"`
	Pareto          ParetoReport      `json:"pareto"`
	Candidates      []*Candidate      `json:"candidates"`
	TuneReport      *TuneReport       `json:"tune_report,omitempty"`
	Dispatch        *DispatchArtifact `json:"dispatch,omitempty"`
}
