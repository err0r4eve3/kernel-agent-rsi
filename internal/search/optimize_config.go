package search

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OptimizeConfig configures the deterministic evaluation, autotune, and campaign engine.
type OptimizeConfig struct {
	ControlPath             string                         `json:"control_path,omitempty"`
	Cases                   []int                          `json:"cases,omitempty"`
	CaseFeatures            [][]float64                    `json:"case_features,omitempty"`
	CaseWorkloads           []verify.AttentionWorkloadSpec `json:"case_workloads,omitempty"`
	Strategy                Strategy                       `json:"strategy,omitempty"`
	BeamWidth               int                            `json:"beam_width,omitempty"`
	NumIslands              int                            `json:"num_islands,omitempty"`
	MigrationInterval       int                            `json:"migration_interval,omitempty"`
	Budget                  int                            `json:"budget,omitempty"`
	WallBudgetSec           int                            `json:"wall_budget_sec,omitempty"`
	MaxRepairAttempts       int                            `json:"max_repair_attempts,omitempty"`
	DisableEarlyStop        bool                           `json:"disable_early_stop,omitempty"`
	AvailableFamilies       []string                       `json:"available_families,omitempty"`
	Adapter                 *adapter.Runner                `json:"-"`
	T1Resident              *adapter.ResidentWorker        `json:"-"`
	Verifier                *verify.Client                 `json:"-"`
	MemoryStore             *memory.Store                  `json:"-"`
	KBStore                 *kb.Store                      `json:"-"`
	ArchSpec                *verify.ArchSpec               `json:"arch_spec,omitempty"`
	HostGuard               *adapter.HostGuardConfig       `json:"host_guard,omitempty"`
	TuneSpace               *TuneSpace                     `json:"tune_space,omitempty"`
	MultiFidelityTune       bool                           `json:"multi_fidelity_tune,omitempty"`
	PromoteTopK             int                            `json:"promote_top_k,omitempty"`
	RSIDreamInterval        int                            `json:"rsi_dream_interval,omitempty"`
	EnableAutoRouter        bool                           `json:"enable_auto_router,omitempty"`
	StateFile               string                         `json:"state_file,omitempty"`
	OutputDir               string                         `json:"output_dir,omitempty"`
	CacheFile               string                         `json:"cache_file,omitempty"`
	SkipT0                  bool                           `json:"skip_t0,omitempty"`
	TimingMode              string                         `json:"timing_mode,omitempty"`
	FlushBytes              int64                          `json:"flush_bytes,omitempty"`
	PairedProcs             int                            `json:"paired_procs,omitempty"`
	PairedSamples           int                            `json:"paired_samples,omitempty"`
	Monitor                 string                         `json:"monitor,omitempty"`
	DeviceIndices           []int                          `json:"devices,omitempty"`
	GPUCostPerSecUSD        float64                        `json:"gpu_cost_per_sec_usd,omitempty"`
	ProfileSummary          string                         `json:"profile_summary,omitempty"`
	CaseWeights             map[int]float64                `json:"case_weights,omitempty"`
	SkipChampionConfirm     bool                           `json:"skip_champion_confirm,omitempty"`
	ProfileCmd              []string                       `json:"profile_cmd,omitempty"`
	Seed                    int                            `json:"seed,omitempty"`
	LintPolicy              *verify.PreflightPolicy        `json:"lint_policy,omitempty"`
	ResidentCmd             []string                       `json:"resident_cmd,omitempty"`
	LockKernelSignatures    bool                           `json:"lock_kernel_signatures,omitempty"`
	DisableAntiTrivialGate  bool                           `json:"disable_anti_trivial_gate,omitempty"`
	MaxStagingRegressionPct float64                        `json:"max_staging_regression_pct,omitempty"`
	ProtectedPatterns       []string                       `json:"protected_patterns,omitempty"`
	ForbidWholeFile         bool                           `json:"forbid_whole_file,omitempty"`
	MaxEdits                int                            `json:"max_edits,omitempty"`
	MaxReplaceBytes         int                            `json:"max_replace_bytes,omitempty"`

	Store            *store.DB            `json:"-"`
	CampaignID       string               `json:"campaign_id,omitempty"`
	SealRoot         string               `json:"seal_root,omitempty"`
	VerifierRulesDir string               `json:"verifier_rules_dir,omitempty"`
	MemoryRoot       string               `json:"memory_root,omitempty"`
	DBPath           string               `json:"db_path,omitempty"`
	Scheduler        *scheduler.Scheduler `json:"-"`
	Probes           *probe.Registry      `json:"-"`
	ProfilerBackend  string               `json:"profiler_backend,omitempty"`
	SearchResidentT2 bool                 `json:"search_resident_t2,omitempty"`
	ObjectiveMode    string               `json:"objective_mode,omitempty"`
	EnableDropout    bool                 `json:"enable_dropout,omitempty"`
	// dropoutHarmfulOnly keeps hunks that cost nothing measurable, compares with the baseline first, and
	// explains itself in finalAblation. Campaigns set it: a neutral hunk may guard an input no case covers.
	dropoutHarmfulOnly bool
	NoveltyMaxSim      float64 `json:"novelty_max_sim,omitempty"`

	T1PruneMaxRegressionPct float64         `json:"t1_prune_max_regression_pct,omitempty"`
	T1PruneAuditRate        float64         `json:"t1_prune_audit_rate,omitempty"`
	AdaptiveT2              bool            `json:"adaptive_t2,omitempty"`
	EnableLongHorizon       bool            `json:"enable_long_horizon,omitempty"`
	WaveWidth               int             `json:"wave_width,omitempty"`
	LibEffBaselineUs        map[int]float64 `json:"lib_eff_baseline_us,omitempty"`
	RooflineRho             float64         `json:"roofline_rho,omitempty"`
	IRFilePath              string          `json:"ir_file_path,omitempty"`
	EnableProfileClustering bool            `json:"enable_profile_clustering,omitempty"`
	HardwareProfileID       string          `json:"hardware_profile_id,omitempty"`
	HardwareDir             string          `json:"hardware_dir,omitempty"`
	ShortBudget             bool            `json:"short_budget,omitempty"`
	PromotionRule           string          `json:"promotion_rule,omitempty"`
	GuardrailPct            float64         `json:"guardrail_pct,omitempty"`
	GuardrailMaxPairs       int             `json:"guardrail_max_pairs,omitempty"`
	ReuseResults            bool            `json:"reuse_results,omitempty"`
	ParallelCompile         bool            `json:"parallel_compile,omitempty"`
	DdminMaxTests           int             `json:"ddmin_max_tests,omitempty"`
}

// DefaultCampaignOptimizeConfig returns the typed default OptimizeConfig used when initializing a campaign.
func DefaultCampaignOptimizeConfig() OptimizeConfig {
	return OptimizeConfig{
		Strategy:                StrategyMAPElites,
		Budget:                  4,
		MaxRepairAttempts:       3,
		TimingMode:              "cold",
		FlushBytes:              256 << 20,
		ObjectiveMode:           "geomean",
		T1PruneMaxRegressionPct: -2.0,
		T1PruneAuditRate:        0.10,
		AdaptiveT2:              true,
		EnableLongHorizon:       true,
		PromotionRule:           "strict",
		GuardrailPct:            3.0,
		GuardrailMaxPairs:       16,
		ReuseResults:            true,
		ParallelCompile:         true,
		DdminMaxTests:           8,
	}
}

// LoadOptimizeConfigFile decodes an optional JSON config file onto DefaultCampaignOptimizeConfig(),
// preserving explicit false/0 JSON values and returning the lower-cased set of non-null JSON keys.
func LoadOptimizeConfigFile(path string) (OptimizeConfig, map[string]bool, error) {
	cfg := DefaultCampaignOptimizeConfig()
	keys := map[string]bool{}
	if strings.TrimSpace(path) == "" {
		return cfg, keys, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return cfg, nil, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return cfg, nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	for k, v := range fields {
		if string(v) != "null" {
			keys[strings.ToLower(k)] = true
		}
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	if cfg.ShortBudget && !keys["strategy"] {
		cfg.Strategy = StrategySingleTree
	}
	if cfg.ShortBudget && !keys["max_repair_attempts"] {
		cfg.MaxRepairAttempts = 1
	}
	return cfg, keys, nil
}

// SlowLLMTelemetry tracks evaluation, gating, and sweep metrics recorded across a campaign run.
type SlowLLMTelemetry struct {
	OrchestratorMode       string  `json:"orchestrator_mode,omitempty"`
	TotalInputTokens       int     `json:"total_input_tokens,omitempty"`
	TotalOutputTokens      int     `json:"total_output_tokens,omitempty"`
	TotalReasoningTokens   int     `json:"total_reasoning_tokens,omitempty"`
	TotalLLMMs             int64   `json:"total_llm_ms,omitempty"`
	ZeroLLMSteps           int     `json:"zero_llm_steps"`
	CandidatesEvaluated    int     `json:"candidates_evaluated"`
	TotalEvalMs            int64   `json:"total_eval_ms"`
	WallSec                float64 `json:"wall_sec"`
	ZeroLLMEvals           int     `json:"zero_llm_evals"`
	AutotuneTrials         int     `json:"autotune_trials"`
	PortfolioSpeedup       float64 `json:"portfolio_speedup"`
	RouterSynthesized      bool    `json:"router_synthesized"`
	RouterHeaderPath       string  `json:"router_header_path,omitempty"`
	RSIGatesPassed         int     `json:"rsi_gates_passed"`
	ChampionConfirmRuns    int     `json:"champion_confirm_runs"`
	ChampionConfirmed      bool    `json:"champion_confirmed"`
	IdenticalBinarySkips   int     `json:"identical_binary_skips"`
	ProfileRuns            int     `json:"profile_runs"`
	LockRejects            int     `json:"lock_rejects"`
	TrivialNoopRejects     int     `json:"trivial_noop_rejects"`
	StagedCandidates       int     `json:"staged_candidates"`
	StagedPromotions       int     `json:"staged_promotions"`
	FirstTryValidPct       float64 `json:"first_try_valid_pct,omitempty"`
	T1PrunedT2Skips        int     `json:"t1_pruned_t2_skips,omitempty"`
	T2ProcsSaved           int     `json:"t2_procs_saved,omitempty"`
	AutoRepairsApplied     int     `json:"auto_repairs_applied,omitempty"`
	PlateauEscapes         int     `json:"plateau_escapes,omitempty"`
	BanditWarmPriorsLoaded int     `json:"bandit_warm_priors_loaded,omitempty"`
	SlowFastPairsSaved     int     `json:"slow_fast_pairs_saved,omitempty"`
	PlaybookBulletsApplied int     `json:"playbook_bullets_applied,omitempty"`
	BestRooflinePct        float64 `json:"best_roofline_pct,omitempty"`
	T0LintRejects          int     `json:"t0_lint_rejects,omitempty"`
	PatchGuardRejects      int     `json:"patch_guard_rejects,omitempty"`
	OracleRejects          int     `json:"oracle_rejects,omitempty"`
	CheckMeasurementCount  int     `json:"check_measurement_count,omitempty"`
	RealKernelCandidates   int     `json:"real_kernel_candidates,omitempty"`
	BestHasDeviceKernel    bool    `json:"best_has_device_kernel,omitempty"`
	ResultReuses           int     `json:"result_reuses,omitempty"`
	PrecompiledTrials      int     `json:"precompiled_trials,omitempty"`
	PrecompileMs           int64   `json:"precompile_ms,omitempty"`
	IsolationChecks        int     `json:"isolation_checks,omitempty"`
	IsolatedFailures       int     `json:"isolated_failures,omitempty"`
	AttributionSteps       int     `json:"attribution_steps,omitempty"`
}

// OptimizeSummary captures archive, telemetry, and attribution summaries of an evaluation run.
type OptimizeSummary struct {
	Strategy        Strategy          `json:"strategy"`
	IterationsRun   int               `json:"iterations_run"`
	RepairTries     int               `json:"repair_tries"`
	Duplicates      int               `json:"duplicates_skipped"`
	Best            *Candidate        `json:"best,omitempty"`
	StopReason      string            `json:"stop_reason,omitempty"`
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
