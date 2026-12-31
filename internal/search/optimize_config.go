package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OptimizeConfig configures the deterministic evaluation, autotune, and campaign engine.
type OptimizeConfig struct {
	ControlPath            string                         `json:"control_path,omitempty"`
	Cases                  []int                          `json:"cases,omitempty"`
	CaseFeatures           [][]float64                    `json:"case_features,omitempty"`
	CaseWorkloads          []verify.AttentionWorkloadSpec `json:"case_workloads,omitempty"`
	CaseSpecs              map[int]verify.CasePhysicsSpec `json:"case_specs,omitempty"`
	Strategy               Strategy                       `json:"strategy,omitempty"`
	BeamWidth              int                            `json:"-"`
	NumIslands             int                            `json:"-"`
	MigrationInterval      int                            `json:"-"`
	WallBudgetSec          int                            `json:"-"`
	MaxRepairAttempts      int                            `json:"-"`
	DisableEarlyStop       bool                           `json:"disable_early_stop,omitempty"`
	AvailableFamilies      []string                       `json:"available_families,omitempty"`
	Adapter                *adapter.Runner                `json:"-"`
	T1Resident             *adapter.ResidentWorker        `json:"-"`
	Verifier               *verify.Client                 `json:"-"`
	MemoryStore            *memory.Store                  `json:"-"`
	KBStore                *kb.Store                      `json:"-"`
	ArchSpec               *verify.ArchSpec               `json:"arch_spec,omitempty"`
	HostGuard              *adapter.HostGuardConfig       `json:"host_guard,omitempty"`
	EnableAutoRouter       bool                           `json:"-"`
	StateFile              string                         `json:"-"`
	OutputDir              string                         `json:"-"`
	CacheFile              string                         `json:"-"`
	SkipT0                 bool                           `json:"skip_t0,omitempty"`
	TimingMode             string                         `json:"timing_mode,omitempty"`
	FlushBytes             int64                          `json:"flush_bytes,omitempty"`
	PairedProcs            int                            `json:"paired_procs,omitempty"`
	PairedSamples          int                            `json:"paired_samples,omitempty"`
	Monitor                string                         `json:"monitor,omitempty"`
	DeviceIndices          []int                          `json:"devices,omitempty"`
	ProfileSummary         string                         `json:"-"`
	CaseWeights            map[int]float64                `json:"case_weights,omitempty"`
	SkipChampionConfirm    bool                           `json:"-"`
	ProfileCmd             []string                       `json:"profile_cmd,omitempty"`
	Seed                   int                            `json:"seed,omitempty"`
	OracleConfig           map[string]any                 `json:"oracle_config,omitempty"`
	LintPolicy             *verify.PreflightPolicy        `json:"lint_policy,omitempty"`
	ResidentCmd            []string                       `json:"resident_cmd,omitempty"`
	LockKernelSignatures   bool                           `json:"-"`
	DisableAntiTrivialGate bool                           `json:"-"`
	ProtectedPatterns      []string                       `json:"protected_patterns,omitempty"`
	ForbidWholeFile        bool                           `json:"-"`
	MaxEdits               int                            `json:"-"`
	MaxReplaceBytes        int                            `json:"-"`

	Store            *store.DB            `json:"-"`
	CampaignID       string               `json:"campaign_id,omitempty"`
	SealRoot         string               `json:"-"`
	VerifierRulesDir string               `json:"verifier_rules_dir,omitempty"`
	MemoryRoot       string               `json:"memory_root,omitempty"`
	Scheduler        *scheduler.Scheduler `json:"-"`
	Probes           *probe.Registry      `json:"-"`
	ProfilerBackend  string               `json:"profiler_backend,omitempty"`
	SearchResidentT2 bool                 `json:"search_resident_t2,omitempty"`
	ObjectiveMode    string               `json:"objective_mode,omitempty"`
	EnableDropout    bool                 `json:"-"`
	// dropoutHarmfulOnly keeps hunks that cost nothing measurable, compares with the baseline first, and
	// explains itself in finalAblation. Campaigns set it: a neutral hunk may guard an input no case covers.
	dropoutHarmfulOnly bool
	// taskName preserves the canonical operator task name before campaignRunConfig replaces ControlPath
	// with the content-addressed sealed copy under <campaignDir>/sources/<sha256>.<ext>.
	taskName       string
	archSpecLocked bool // CampaignSpec.ArchSpecLocked
	// originControlPath preserves the original baseline file path before campaignRunConfig points
	// ControlPath at the sealed content-addressed copy, so colocated contracts and source maps resolve.
	originControlPath string

	T1PruneMaxRegressionPct float64         `json:"-"`
	T1PruneAuditRate        float64         `json:"-"`
	AdaptiveT2              bool            `json:"adaptive_t2,omitempty"`
	EnableLongHorizon       bool            `json:"-"`
	WaveWidth               int             `json:"-"`
	LibEffBaselineUs        map[int]float64 `json:"-"`
	RooflineRho             float64         `json:"-"`
	IRFilePath              string          `json:"ir_file_path,omitempty"`
	HardwareProfileID       string          `json:"hardware_profile_id,omitempty"`
	HardwareDir             string          `json:"hardware_dir,omitempty"`
	ShortBudget             bool            `json:"-"`
	PromotionRule           string          `json:"promotion_rule,omitempty"`
	GuardrailPct            float64         `json:"guardrail_pct,omitempty"`
	GuardrailMaxPairs       int             `json:"guardrail_max_pairs,omitempty"`
	// KBHoldoutSameTask hides the knowledge cards about the campaign's own operator, for a benchmark of the search itself.
	KBHoldoutSameTask bool `json:"kb_holdout_same_task,omitempty"`
	// MultiStart enables successive-halving parallel structure starts sharing the campaign budget.
	MultiStart    *MultiStartConfig `json:"multi_start,omitempty"`
	ReuseResults  bool              `json:"-"`
	DdminMaxTests int               `json:"-"`
}

// MultiStartConfig configures parallel structure exploration followed by budget concentration on the leader.
type MultiStartConfig struct {
	Starts     int      `json:"starts,omitempty"`
	Structures []string `json:"structures,omitempty"`
}

// EffectiveCaseSpecs merges CaseWorkloads-derived minimum physics bounds with explicit CaseSpecs
// overrides so every T2 entry point enforces consistent directional ByteFloor and Roofline checks.
func (c OptimizeConfig) EffectiveCaseSpecs() map[int]verify.CasePhysicsSpec {
	if len(c.CaseWorkloads) == 0 && len(c.CaseSpecs) == 0 {
		return nil
	}
	out := make(map[int]verify.CasePhysicsSpec, max(len(c.CaseWorkloads), len(c.CaseSpecs)))
	for i, w := range c.CaseWorkloads {
		if i >= len(c.Cases) {
			break
		}
		if spec, ok := verify.PhysicsSpecFromAttentionWorkload(w); ok {
			out[c.Cases[i]] = spec
		}
	}
	for cid, spec := range c.CaseSpecs {
		out[cid] = spec
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// EffectiveSeed returns c.Seed when non-zero, otherwise the canonical default seed (20260101)
// shared by funnel.ScreenConfig, quick/sweep measureVia, and ResidentWorker profiling.
func (c OptimizeConfig) EffectiveSeed() int {
	if c.Seed == 0 {
		return 20260101
	}
	return c.Seed
}

// BuildScreenConfig builds the canonical funnel.ScreenConfig from OptimizeConfig so every
// CLI, orchestrator, and campaign entry point inherits identical physics specs, policy, and objective settings.
func (c OptimizeConfig) BuildScreenConfig(ctx context.Context, candPath string) funnel.ScreenConfig {
	sc := funnel.NewScreenConfig(ctx, c.ControlPath, candPath, c.Cases)
	sc.Adapter = c.Adapter
	sc.T1Resident = c.T1Resident
	sc.ResidentT2 = c.SearchResidentT2
	sc.ObjectiveMode = c.ObjectiveMode
	sc.Verifier = c.Verifier
	sc.MemoryStore = c.MemoryStore
	sc.ArchSpec = c.ArchSpec
	sc.CaseSpecs = c.EffectiveCaseSpecs()
	sc.Policy = c.LintPolicy
	sc.CaseWeights = c.CaseWeights
	sc.Seed = c.EffectiveSeed()
	sc.SkipT0 = c.SkipT0
	sc.TimingMode = c.TimingMode
	sc.FlushBytes = c.FlushBytes
	sc.PairedProcs = c.PairedProcs
	sc.PairedSamples = c.PairedSamples
	sc.Monitor = c.Monitor
	sc.OracleConfig = c.OracleConfig
	sc.T1PruneMaxRegressionPct = c.T1PruneMaxRegressionPct
	sc.T1PruneAuditRate = c.T1PruneAuditRate
	sc.AdaptiveT2 = c.AdaptiveT2
	sc.PromotionRule = c.PromotionRule
	sc.GuardrailPct = c.GuardrailPct
	sc.GuardrailMaxPairs = c.GuardrailMaxPairs
	if len(c.DeviceIndices) > 0 {
		sc.DeviceIndex = c.DeviceIndices[0]
	}
	if !c.DisableEarlyStop && (!c.EnableAutoRouter || len(c.Cases) <= 1) {
		lam := 0.5
		sc.EarlyStopLambda = &lam
	}
	if rc := c.resolveOperatorContract(); rc != nil {
		sc.OperatorContract = rc
	}
	return sc
}

// DefaultCampaignOptimizeConfig returns the typed default OptimizeConfig used when initializing a campaign.
func DefaultCampaignOptimizeConfig() OptimizeConfig {
	return OptimizeConfig{
		Strategy:                StrategyMAPElites,
		MaxRepairAttempts:       3,
		TimingMode:              "cold",
		FlushBytes:              0, // 0 triggers adaptive clamp(4*L2CacheBytes, 8 MiB, 256 MiB); falls back to 256 MiB when L2 is unknown
		ObjectiveMode:           "geomean",
		T1PruneMaxRegressionPct: -2.0,
		T1PruneAuditRate:        0.10,
		AdaptiveT2:              true,
		EnableLongHorizon:       true,
		PromotionRule:           "strict",
		GuardrailPct:            3.0,
		GuardrailMaxPairs:       16,
		ReuseResults:            true,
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
	known := optimizeConfigKeys()
	var unknown []string
	for k, v := range fields {
		lk := strings.ToLower(k)
		if strings.HasPrefix(k, "_") || k == "$schema" { // comments
			continue
		}
		if !slices.Contains(known, lk) {
			unknown = append(unknown, k)
		}
		if string(v) != "null" {
			keys[lk] = true
		}
	}
	if len(unknown) > 0 {
		slices.Sort(unknown)
		return cfg, nil, fmt.Errorf("config %s has keys that nothing reads: %s (known keys: %s)", path, strings.Join(unknown, ", "), strings.Join(known, ", "))
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return cfg, nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	// A relative path in the config starts at the folder of the config, for each command that reads it.
	for _, p := range []*string{&cfg.ControlPath, &cfg.VerifierRulesDir, &cfg.HardwareDir, &cfg.IRFilePath, &cfg.MemoryRoot} {
		if *p != "" && !filepath.IsAbs(*p) && !store.IsDisabledPath(*p) {
			*p = filepath.Join(filepath.Dir(path), *p)
		}
	}
	return cfg, keys, nil
}

// optimizeConfigKeys lists the JSON keys of OptimizeConfig in order.
func optimizeConfigKeys() []string {
	var keys []string
	t := reflect.TypeFor[OptimizeConfig]()
	for i := range t.NumField() {
		if name, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ","); name != "" && name != "-" {
			keys = append(keys, name)
		}
	}
	slices.Sort(keys)
	return keys
}

// SlowLLMTelemetry tracks evaluation, gating, and sweep metrics recorded across a campaign run.
type SlowLLMTelemetry struct {
	OrchestratorMode       string  `json:"orchestrator_mode,omitempty"`
	TotalInputTokens       int     `json:"total_input_tokens,omitempty"`
	TotalOutputTokens      int     `json:"total_output_tokens,omitempty"`
	TotalReasoningTokens   int     `json:"total_reasoning_tokens,omitempty"`
	TotalLLMMs             int64   `json:"total_llm_ms,omitempty"`
	CandidatesEvaluated    int     `json:"candidates_evaluated"`
	TotalEvalMs            int64   `json:"total_eval_ms"`
	RSIGatesPassed         int     `json:"rsi_gates_passed"`
	ChampionConfirmRuns    int     `json:"champion_confirm_runs"`
	ChampionConfirmed      bool    `json:"champion_confirmed"`
	IdenticalBinarySkips   int     `json:"identical_binary_skips"`
	ProfileRuns            int     `json:"profile_runs"`
	LockRejects            int     `json:"lock_rejects"`
	TrivialNoopRejects     int     `json:"trivial_noop_rejects"`
	T1PrunedT2Skips        int     `json:"t1_pruned_t2_skips,omitempty"`
	T2ProcsSaved           int     `json:"t2_procs_saved,omitempty"`
	AutoRepairsApplied     int     `json:"auto_repairs_applied,omitempty"`
	PlateauEscapes         int     `json:"plateau_escapes,omitempty"`
	BanditWarmPriorsLoaded int     `json:"bandit_warm_priors_loaded,omitempty"`
	PlaybookBulletsApplied int     `json:"playbook_bullets_applied,omitempty"`
	BestRooflinePct        float64 `json:"best_roofline_pct,omitempty"`
	T0LintRejects          int     `json:"t0_lint_rejects,omitempty"`
	PatchGuardRejects      int     `json:"patch_guard_rejects,omitempty"`
	OracleRejects          int     `json:"oracle_rejects,omitempty"`
	CheckMeasurementCount  int     `json:"check_measurement_count,omitempty"`
	RealKernelCandidates   int     `json:"real_kernel_candidates,omitempty"`
	ResultReuses           int     `json:"result_reuses,omitempty"`
	IsolationChecks        int     `json:"isolation_checks,omitempty"`
	IsolatedFailures       int     `json:"isolated_failures,omitempty"`
	AttributionSteps       int     `json:"attribution_steps,omitempty"`
}

// OptimizeSummary captures archive, telemetry, and attribution summaries of an evaluation run.
type OptimizeSummary struct {
	Strategy        Strategy          `json:"strategy"`
	IterationsRun   int               `json:"iterations_run"`
	RepairTries     int               `json:"repair_tries"`
	Best            *Candidate        `json:"best,omitempty"`
	StopReason      string            `json:"stop_reason,omitempty"`
	RecordingPath   string            `json:"recording_path,omitempty"`
	AttributionPath string            `json:"attribution_path,omitempty"`
	DropoutHunks    []HunkAttribution `json:"dropout_hunks,omitempty"`
	Telemetry       SlowLLMTelemetry  `json:"telemetry"`
	GridOccupied    int               `json:"grid_occupied"`
	Candidates      []*Candidate      `json:"candidates"`
	Dispatch        *DispatchArtifact `json:"dispatch,omitempty"`
	HardwareSummary string            `json:"hardware_summary,omitempty"`
	LastGuardrail   string            `json:"last_guardrail,omitempty"`
}
