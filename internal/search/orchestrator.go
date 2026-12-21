package search

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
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
	Strategy             Strategy                       `json:"strategy,omitempty"`
	BeamWidth            int                            `json:"beam_width,omitempty"`
	NumIslands           int                            `json:"num_islands,omitempty"`
	MigrationInterval    int                            `json:"migration_interval,omitempty"`
	Budget               int                            `json:"budget,omitempty"`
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
	OrchestratorMode    string   `json:"orchestrator_mode,omitempty"` // auto|plan-execute|pipelined|sequential
	EnablePrefixSession *bool    `json:"enable_prefix_session,omitempty"`
	MaxSessionTurns     int      `json:"max_session_turns,omitempty"`
	Planner             Planner  `json:"-"`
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
	Store             *store.DB            `json:"-"`
	CampaignID        string               `json:"campaign_id,omitempty"`
	SealRoot          string               `json:"seal_root,omitempty"`
	Scheduler         *scheduler.Scheduler `json:"-"`
	Probes            *probe.Registry      `json:"-"`
	OrchestrateClient *gateway.LLMClient   `json:"-"`
	UseToolMicroLoop  bool                 `json:"use_tool_micro_loop,omitempty"`
	NoveltyMaxSim     float64              `json:"novelty_max_sim,omitempty"`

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
}

// orchestrateProposer adapts the canonical L3 orchestrate.Orchestrator into search.Proposer.
type orchestrateProposer struct {
	orch *orchestrate.Orchestrator
}

func (p *orchestrateProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	res, err := p.orch.RunStep(ctx, orchestrate.StepInput{
		ParentSource:   req.ParentSource,
		Brief:          req.Brief,
		MaxSourceBytes: req.MaxSourceBytes,
		SystemPrompt:   buildSystemPrompt(req.StaticPrefix),
	}, func(_ context.Context, candSrc string) (bool, string, error) {
		return strings.TrimSpace(candSrc) != "", "", nil
	})
	if err != nil {
		return ProposalResponse{}, err
	}
	if !res.Accepted || strings.TrimSpace(res.FinalSource) == "" {
		return ProposalResponse{}, fmt.Errorf("orchestrate micro-loop did not produce an accepted candidate (%s)", res.StopReason)
	}
	return ProposalResponse{
		CandidateSource: res.FinalSource,
		Family:          req.RecommendedFamily,
		Hypothesis:      "orchestrate:" + res.StopReason,
	}, nil
}

// SlowLLMTelemetry tracks sample-efficiency and async overlap metrics for slow self-hosted LLMs.
type SlowLLMTelemetry struct {
	OrchestratorMode        string  `json:"orchestrator_mode,omitempty"`
	PrefixSessionActive     bool    `json:"prefix_session_active"`
	LLMCalls                int     `json:"llm_calls"`
	FailedLLMCalls          int     `json:"failed_llm_calls"`
	PlannerCalls            int     `json:"planner_calls"`
	ExecutorCalls           int     `json:"executor_calls"`
	ReplanCount             int     `json:"replan_count"`
	ZeroLLMSteps            int     `json:"zero_llm_steps"`
	CandidatesEvaluated     int     `json:"candidates_evaluated"`
	EvaluationsPerLLMCall   float64 `json:"evaluations_per_llm_call"`
	TotalInputTokens        int     `json:"total_input_tokens"`
	TotalCachedTokens       int     `json:"total_cached_tokens"`
	UncachedInputTokens     int     `json:"uncached_input_tokens"`
	TotalOutputTokens       int     `json:"total_output_tokens"`
	TokensPerValidCandidate float64 `json:"tokens_per_valid_candidate"`
	TotalLLMMs              int64   `json:"total_llm_ms"`
	TotalEvalMs             int64   `json:"total_eval_ms"`
	WallSec                 float64 `json:"wall_sec"`
	MeanTokensPerSec        float64 `json:"mean_tokens_per_sec"`
	PrefixCacheHitPct       float64 `json:"prefix_cache_hit_pct"`
	WarmPrefixCacheHitPct   float64 `json:"warm_prefix_cache_hit_pct"`
	ExecutorWarmCacheHitPct float64 `json:"executor_warm_cache_hit_pct"`
	OverlapSavedMs          int64   `json:"overlap_saved_ms"`
	ZeroLLMEvals            int     `json:"zero_llm_evals"`
	CrossoverAttempts       int     `json:"crossover_attempts"`
	CrossoverWins           int     `json:"crossover_wins"`
	AutotuneTrials          int     `json:"autotune_trials"`
	PortfolioSpeedup        float64 `json:"portfolio_speedup"`
	RouterSynthesized       bool    `json:"router_synthesized"`
	RouterHeaderPath        string  `json:"router_header_path,omitempty"`
	RSIGatesPassed          int     `json:"rsi_gates_passed"`
	ChampionConfirmRuns     int     `json:"champion_confirm_runs"`
	ChampionConfirmed       bool    `json:"champion_confirmed"`
	IdenticalBinarySkips    int     `json:"identical_binary_skips"`
	ProfileRuns             int     `json:"profile_runs"`
	LockRejects             int     `json:"lock_rejects"`
	TrivialNoopRejects      int     `json:"trivial_noop_rejects"`
	StagedCandidates        int     `json:"staged_candidates"`
	StagedPromotions        int     `json:"staged_promotions"`
	UncachedTokensPerValid  float64 `json:"uncached_tokens_per_valid,omitempty"`
	TokensPerPctGain        float64 `json:"tokens_per_pct_gain,omitempty"`
	ZeroLLMEvalPct          float64 `json:"zero_llm_eval_pct,omitempty"`
	FirstTryValidPct        float64 `json:"first_try_valid_pct,omitempty"`
	T1PrunedT2Skips         int     `json:"t1_pruned_t2_skips,omitempty"`
	T2ProcsSaved            int     `json:"t2_procs_saved,omitempty"`
	EpochCompactions        int     `json:"epoch_compactions,omitempty"`
	SpeculativeCancels      int     `json:"speculative_cancels,omitempty"`
	Day0TuneTrials          int     `json:"day0_tune_trials,omitempty"`
	AutoRepairsApplied      int     `json:"auto_repairs_applied,omitempty"`
	PlateauEscapes          int     `json:"plateau_escapes,omitempty"`
	BanditWarmPriorsLoaded  int     `json:"bandit_warm_priors_loaded,omitempty"`
	SlowFastPairsSaved      int     `json:"slow_fast_pairs_saved,omitempty"`
	PlaybookBulletsApplied  int     `json:"playbook_bullets_applied,omitempty"`
	BestRooflinePct         float64 `json:"best_roofline_pct,omitempty"`
}

// OptimizeSummary is persisted to output_dir/optimize-summary.json.
type OptimizeSummary struct {
	Strategy      Strategy          `json:"strategy"`
	IterationsRun int               `json:"iterations_run"`
	RepairTries   int               `json:"repair_tries"`
	Duplicates    int               `json:"duplicates_skipped"`
	Best          *Candidate        `json:"best,omitempty"`
	Portfolio     PortfolioSummary  `json:"portfolio"`
	Telemetry     SlowLLMTelemetry  `json:"telemetry"`
	GridOccupied  int               `json:"grid_occupied"`
	Pareto        ParetoReport      `json:"pareto"`
	Candidates    []*Candidate      `json:"candidates"`
	TuneReport    *TuneReport       `json:"tune_report,omitempty"`
	Dispatch      *DispatchArtifact `json:"dispatch,omitempty"`
}

type loopSnapshot struct {
	iter         int
	parentID     string
	parentSource string
	briefText    string
	rec          ActionRecommendation
}

type prefetchedItem struct {
	snap loopSnapshot
	prop ProposalResponse
	err  error
	dur  time.Duration
}

func extractCaseMetrics(verdicts []verify.VerdictResult) (lats map[int]float64, vmap map[int]string, base map[int]float64) {
	lats = make(map[int]float64)
	vmap = make(map[int]string)
	base = make(map[int]float64)
	for _, v := range verdicts {
		var cid int
		switch cv := v.Case.(type) {
		case float64:
			cid = int(cv)
		case int:
			cid = cv
		case json.Number:
			n, _ := cv.Int64()
			cid = int(n)
		default:
			if _, err := fmt.Sscanf(fmt.Sprintf("%v", cv), "%d", &cid); err != nil {
				continue
			}
		}
		vmap[cid] = v.Verdict
		if v.CandidateUs != nil && *v.CandidateUs > 0 {
			lats[cid] = *v.CandidateUs
		}
		if v.ControlUs != nil && *v.ControlUs > 0 {
			base[cid] = *v.ControlUs
		}
	}
	return lats, vmap, base
}

func checkSearchPatchGuard(parentSrc, candSrc string, prop ProposalResponse, cfg OptimizeConfig) string {
	if cfg.SkipT0 {
		return ""
	}
	if cfg.ForbidWholeFile && strings.TrimSpace(prop.CandidateSource) != "" {
		return "whole-file rewrite (candidate_source) is disabled; submit minimal SEARCH/REPLACE edits"
	}
	if cfg.MaxEdits > 0 && (len(prop.Edits)+len(prop.HashlineEdits)) > cfg.MaxEdits {
		return fmt.Sprintf("%d edits exceed limit of %d; keep each patch minimal", len(prop.Edits)+len(prop.HashlineEdits), cfg.MaxEdits)
	}
	if cfg.MaxReplaceBytes > 0 {
		total := 0
		for _, e := range prop.Edits {
			total += len(e.Replace)
		}
		for _, h := range prop.HashlineEdits {
			total += len(h.Content)
		}
		if total > cfg.MaxReplaceBytes {
			return fmt.Sprintf("replace text totals %d bytes, limit %d", total, cfg.MaxReplaceBytes)
		}
	}
	if msg := tools.CheckProtectedParamOverrides(prop.ParamOverrides, cfg.ProtectedPatterns); msg != "" {
		return msg
	}
	return tools.CheckProtectedDiff(parentSrc, candSrc, cfg.ProtectedPatterns)
}

func materializeProposal(parentSource, brokenSource string, prop ProposalResponse) (string, int, error) {
	if strings.TrimSpace(prop.CandidateSource) != "" {
		return prop.CandidateSource, 0, nil
	}
	applyAgainst := func(base string) (string, int, error) {
		cur := base
		repairs := 0
		var err error
		if len(prop.HashlineEdits) > 0 {
			cur, err = patch.ApplyHashlineEdits(cur, prop.HashlineEdits)
			if err != nil {
				return "", repairs, fmt.Errorf("hashline edit apply failed: %w", err)
			}
		}
		if len(prop.Edits) > 0 {
			next, eerr := patch.ApplyEdits(cur, prop.Edits)
			if eerr != nil {
				repairedOps, notes := patch.AutoRepairEdits(cur, prop.Edits)
				if len(notes) > 0 {
					if next2, eerr2 := patch.ApplyEdits(cur, repairedOps); eerr2 == nil {
						next = next2
						eerr = nil
						repairs += len(notes)
					}
				}
			}
			if eerr != nil {
				return "", repairs, fmt.Errorf("patch apply failed: %w", eerr)
			}
			cur = next
		}
		if len(prop.ParamOverrides) > 0 {
			cur, _, err = patch.ApplyParamOverrides(cur, prop.ParamOverrides)
			if err != nil {
				return "", repairs, fmt.Errorf("param override failed: %w", err)
			}
		}
		if strings.TrimSpace(cur) == "" {
			return "", repairs, fmt.Errorf("proposal produced empty source")
		}
		return cur, repairs, nil
	}
	out, rep, err := applyAgainst(parentSource)
	if err != nil && brokenSource != "" && brokenSource != parentSource {
		if out2, rep2, err2 := applyAgainst(brokenSource); err2 == nil {
			return out2, rep2, nil
		}
	}
	return out, rep, err
}

// RunOptimize executes the autonomous search loop (kopt) strictly decoupled from the judge (funnel).
// When PrefetchDepth >= 1, LLM generation overlaps with single-GPU evaluation in a safe producer-consumer pipeline.
func RunOptimize(ctx context.Context, cfg OptimizeConfig) (OptimizeSummary, error) {
	if cfg.Proposer == nil {
		return OptimizeSummary{}, fmt.Errorf("OptimizeConfig.Proposer is required")
	}
	if cfg.Budget <= 0 {
		cfg.Budget = 3
	}
	if cfg.MaxRepairAttempts <= 0 {
		cfg.MaxRepairAttempts = 3
	}
	if cfg.MaxBriefBytes <= 0 {
		cfg.MaxBriefBytes = brief.DefaultMaxBytes
	}
	runStart := time.Now()
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 1
	}
	if cfg.PlanHorizon <= 0 {
		cfg.PlanHorizon = 3
	}
	if cfg.ReplanOnGainPct <= 0 {
		cfg.ReplanOnGainPct = 10.0
	}
	if cfg.ReplanAfterFailures <= 0 {
		cfg.ReplanAfterFailures = 2
	}
	outDir := cfg.OutputDir
	if outDir == "" {
		var err error
		outDir, err = os.MkdirTemp("", "karsi-opt-*")
		if err != nil {
			return OptimizeSummary{}, err
		}
	}
	_ = os.MkdirAll(outDir, 0o755)
	sharedCache := filepath.Join(outDir, "shared-caches")
	_ = os.MkdirAll(sharedCache, 0o755)
	cacheFile := cfg.CacheFile
	if cacheFile == "" {
		cacheFile = filepath.Join(outDir, "t1-cache.json")
	}
	sourceCacheDir := func(srcPath string) string {
		if sha, serr := adapter.SHA256File(srcPath); serr == nil && len(sha) >= 16 {
			return filepath.Join(sharedCache, "cache-"+sha[:16])
		}
		return sharedCache
	}

	ctrlRaw, err := os.ReadFile(cfg.ControlPath)
	if err != nil {
		return OptimizeSummary{}, err
	}
	ext := filepath.Ext(cfg.ControlPath)
	if ext == "" {
		ext = ".txt"
	}

	archPath := cfg.StateFile
	banditPath := ""
	if archPath != "" {
		banditPath = archPath + ".bandit.json"
	}

	var arch *Archive
	var bandit *Bandit
	if archPath != "" {
		if loaded, lerr := LoadArchive(archPath); lerr == nil {
			arch = loaded
		}
		if loadedB, berr := LoadBandit(banditPath); berr == nil {
			bandit = loadedB
		}
	}
	if arch == nil {
		arch = NewArchive(cfg.Strategy, cfg.BeamWidth, cfg.NumIslands, cfg.MigrationInterval)
		arch.Record(Candidate{
			ID:         "root",
			Family:     "baseline",
			SourcePath: cfg.ControlPath,
			Verdict:    "CONTROL_ONLY",
			SpeedupPct: 0.0,
			Island:     0,
			Valid:      true,
		}, string(ctrlRaw))
	}
	if bandit == nil {
		bandit = NewBandit()
	}

	var mu sync.Mutex
	defaultDev := 0
	if len(cfg.DeviceIndices) > 0 {
		defaultDev = cfg.DeviceIndices[0]
	}
	baselineUs := make(map[int]float64)
	headroomUs := make(map[int]float64)
	var headroomLines []string
	var lastResourceDiffSummary string
	var lastNumericalDiagSummary string
	var lastCandidateEvidence string
	var failureDigests []string
	var points []CostPoint
	triedCrossovers := make(map[string]bool)
	sum := OptimizeSummary{Strategy: arch.Strategy}
	var tpsSum float64
	var tpsCnt int
	var totalPromptTok, totalCachedTok, totalOutputTok int
	var warmPromptTok, warmCachedTok int
	var execWarmPromptTok, execWarmCachedTok int
	var firstCallRecorded, firstExecRecorded bool
	var totalLLMMs, totalEvalMs int64
	var firstTryAttempts, firstTryValid int
	seenCanonical := make(map[string]bool)
	if len(ctrlRaw) > 0 {
		seenCanonical[CanonicalCodeHash(string(ctrlRaw))] = true
	}
	episodesSinceDream := 0
	var lastOutcomeLine string
	var lastGuardrailLine string

	// Auto-assemble canonical probe registry and unified resource scheduler.
	probeReg := cfg.Probes
	if probeReg == nil {
		probeReg = probe.NewRegistry()
	}
	if cfg.Store != nil {
		probeReg.WithStore(cfg.Store)
	}
	var preflightIDs []string
	if cfg.HostGuard != nil && (cfg.HostGuard.MinFreeMemMB > 0 || cfg.HostGuard.MaxRunnableProcs > 0) {
		probeReg.Register(probe.HostProbe{Config: probe.HostConfig{
			ID:               "host",
			MinFreeMemMB:     cfg.HostGuard.MinFreeMemMB,
			MaxRunnableProcs: cfg.HostGuard.MaxRunnableProcs,
		}})
		preflightIDs = append(preflightIDs, "host")
	}
	if cfg.Monitor != "" && cfg.Monitor != "noop" {
		if gp, gerr := probe.NewGPUProbe(probe.GPUConfig{
			ID:          fmt.Sprintf("gpu-%d", defaultDev),
			Backend:     cfg.Monitor,
			DeviceIndex: defaultDev,
		}); gerr == nil {
			probeReg.Register(gp)
		}
	}
	sched := cfg.Scheduler
	if sched == nil {
		sched = scheduler.New(probeReg, nil, cfg.OrchestrateClient, cfg.Store)
	}
	campaignID := cfg.CampaignID
	if campaignID == "" {
		campaignID = "default"
	}
	var campMgr *campaign.Manager
	if cfg.Store != nil {
		if eerr := cfg.Store.EnsureCampaign(ctx, campaignID, campaignID); eerr != nil {
			return OptimizeSummary{}, fmt.Errorf("ensure campaign %q: %w", campaignID, eerr)
		}
		campMgr = campaign.NewManager(cfg.Store)
		if cfg.SealRoot != "" {
			if _, serr := campMgr.VerifySealed(ctx, campaignID, cfg.SealRoot); serr != nil {
				return OptimizeSummary{}, fmt.Errorf("campaign sealed manifest check failed: %w", serr)
			}
		}
	}
	noveltyGate := evo.NoveltyGate{K: 4, MaxSimilarity: cfg.NoveltyMaxSim}
	var noveltyArchive []string
	if len(ctrlRaw) > 0 {
		noveltyArchive = append(noveltyArchive, string(ctrlRaw))
	}

	// Optional L3 dual-model tool micro-loop orchestrator when caller supplies OrchestrateClient.
	// Leave Loop.Registry nil so orchestrate.RunProposalLoop constructs a per-step registry with
	// live SourceProvider and OnPatchChecked tracker bound to the current candidate.
	if cfg.UseToolMicroLoop && cfg.OrchestrateClient != nil && cfg.Proposer == nil {
		toolOrch := &orchestrate.Orchestrator{
			Loop: orchestrate.LoopConfig{
				Client:   cfg.OrchestrateClient,
				Verifier: cfg.Verifier,
				Policy:   cfg.LintPolicy,
				ArchSpec: cfg.ArchSpec,
			},
			Seen: seenCanonical,
		}
		cfg.Proposer = &orchestrateProposer{orch: toolOrch}
	}

	// Precompute analytical FlashMLA/DSA headroom when workloads + ArchSpec are provided.
	if cfg.ArchSpec != nil && len(cfg.CaseWorkloads) > 0 && cfg.Verifier != nil {
		for i, wl := range cfg.CaseWorkloads {
			if i >= len(cfg.Cases) {
				break
			}
			cid := cfg.Cases[i]
			if arep, aerr := cfg.Verifier.AttentionRoofline(wl, *cfg.ArchSpec); aerr == nil {
				headroomUs[cid] = arep.HeadroomUs
				line := fmt.Sprintf("case %d (%s): headroom=%.1fus (%.0f%%)", cid, arep.Regime, arep.HeadroomUs, arep.HeadroomPct)
				if arep.WaveEfficiency != nil {
					line += fmt.Sprintf(", wave_eff=%.2f", *arep.WaveEfficiency)
				}
				if arep.SuggestedNumSplits != nil && *arep.SuggestedNumSplits > 1 {
					line += fmt.Sprintf(", suggested_splits=%d", *arep.SuggestedNumSplits)
				}
				headroomLines = append(headroomLines, line)
			}
		}
	}

	// Profile the baseline once before iteration 0 when no static ProfileSummary is supplied.
	if cfg.ProfileSummary == "" && len(cfg.ProfileCmd) > 0 && len(cfg.Cases) > 0 {
		var prof string
		probeReg.Register(probe.NewFuncProbe("baseline-profile", probe.KindProfiler, func(pctx context.Context) probe.Report {
			prof = runProfileCmd(pctx, cfg.ProfileCmd, cfg.ControlPath, cfg.Cases[0], sourceCacheDir(cfg.ControlPath))
			st := probe.StatusPass
			if prof == "" {
				st = probe.StatusWarn
			}
			return probe.Report{Status: st, Metrics: map[string]any{"bytes": len(prof)}}
		}))
		_, _ = probeReg.RunOne(ctx, "baseline-profile")
		if prof != "" {
			cfg.ProfileSummary = "baseline (root):\nprofile: " + prof
			sum.Telemetry.ProfileRuns++
		}
	}

	// Build APC-friendly static prefix once across the entire run (rules + protocol + ArchSpec + headroom + baseline profile + KB).
	var archSummary string
	if cfg.ArchSpec != nil {
		var parts []string
		if cfg.ArchSpec.WarpSize != nil && *cfg.ArchSpec.WarpSize > 0 {
			parts = append(parts, fmt.Sprintf("warp=%d", *cfg.ArchSpec.WarpSize))
		}
		if cfg.ArchSpec.MaxThreadsPerCU != nil && *cfg.ArchSpec.MaxThreadsPerCU > 0 {
			parts = append(parts, fmt.Sprintf("max_threads_per_cu=%d", *cfg.ArchSpec.MaxThreadsPerCU))
		}
		if cfg.ArchSpec.MaxSharedMemPerCUBytes != nil && *cfg.ArchSpec.MaxSharedMemPerCUBytes > 0 {
			parts = append(parts, fmt.Sprintf("smem_per_cu=%dB", *cfg.ArchSpec.MaxSharedMemPerCUBytes))
		}
		if cfg.ArchSpec.MaxRegsPerCU != nil && *cfg.ArchSpec.MaxRegsPerCU > 0 {
			parts = append(parts, fmt.Sprintf("regs_per_cu=%d", *cfg.ArchSpec.MaxRegsPerCU))
		}
		archSummary = strings.Join(parts, ", ")
	}
	// Wire v4 long-horizon evolution + SQLite experience store + Bandit warm-start.
	var lh *longHorizonEngine
	if cfg.EnableLongHorizon || cfg.Store != nil {
		lhArchTag := ""
		if cfg.ArchSpec != nil && cfg.ArchSpec.Name != "" {
			lhArchTag = strings.TrimSpace(cfg.ArchSpec.Name)
		}
		lh = newLongHorizonEngine(ctx, cfg.Store, campaignID, lhArchTag, cfg.NumIslands)
		lh.waveWidth = cfg.WaveWidth
		if lh.waveWidth == 0 && cfg.ArchSpec != nil && cfg.ArchSpec.WarpSize != nil {
			lh.waveWidth = int(*cfg.ArchSpec.WarpSize)
		}
		if bandit.Steps == 0 && (cfg.MemoryStore != nil || cfg.Store != nil) {
			sum.Telemetry.BanditWarmPriorsLoaded = WarmStartBandit(ctx, bandit, cfg.MemoryStore, cfg.Store)
		}
	}
	// v5: Optional counter-free lowered IR diagnosis injected into brief evidence.
	if cfg.IRFilePath != "" && cfg.Verifier != nil {
		if irBytes, err := os.ReadFile(cfg.IRFilePath); err == nil {
			if irRep, derr := cfg.Verifier.DiagnoseIR(string(irBytes), "auto"); derr == nil && irRep.Summary != "" {
				if cfg.ProfileSummary != "" {
					cfg.ProfileSummary += "\n"
				}
				cfg.ProfileSummary += irRep.Summary
			}
		}
	}
	// v5: Seed Masked-UCB hardware saturation when RooflineRho is supplied.
	if cfg.RooflineRho > 0 {
		bandit.SetHardwareSaturation(cfg.RooflineRho, 0.0, 0.75)
	}
	if cfg.EnableGuidedJSON {
		if op, ok := cfg.Proposer.(*OpenAICompatProposer); ok {
			op.GuidedJSON = true
		}
		if pp, ok := cfg.Planner.(*OpenAICompatProposer); ok {
			pp.GuidedJSON = true
		}
	}
	if cfg.EnableHashlineEdits {
		if op, ok := cfg.Proposer.(*OpenAICompatProposer); ok {
			op.EnableHashlineEdits = true
		}
	}
	staticPrefix := brief.BuildImmutablePrefix(cfg.KBStore, archSummary, cfg.ProfileSummary, headroomLines, 2400)

	// Determine effective orchestrator mode.
	orchMode := strings.ToLower(strings.TrimSpace(cfg.OrchestratorMode))
	if orchMode == "" || orchMode == "auto" {
		switch {
		case cfg.Planner != nil:
			orchMode = "plan-execute"
		case cfg.PrefetchDepth >= 1 && cfg.Budget > 1:
			orchMode = "pipelined"
		default:
			orchMode = "sequential"
		}
	}
	sum.Telemetry.OrchestratorMode = orchMode

	// Enable append-only PrefixSession automatically for OpenAICompatProposer (unless explicitly disabled).
	usePrefixSession := false
	if cfg.EnablePrefixSession != nil {
		usePrefixSession = *cfg.EnablePrefixSession
	} else if _, ok := cfg.Proposer.(*OpenAICompatProposer); ok {
		usePrefixSession = true
	}
	var execSession *PrefixSession
	var planSession *PrefixSession
	sessionPath := ""
	if cfg.StateFile != "" {
		sessionPath = cfg.StateFile + ".session.json"
	}
	if usePrefixSession {
		sysPrompt := buildSystemPrompt(staticPrefix)
		if sessionPath != "" {
			if loaded, lerr := LoadPrefixSession(sessionPath); lerr == nil {
				execSession = loaded
			}
		}
		if execSession == nil {
			execSession = NewPrefixSessionWithOptions(sysPrompt, string(ctrlRaw), cfg.MaxSourcePromptBytes, cfg.MaxSessionTurns, cfg.EnableHashlineEdits)
		}
		if canSharePrefixSession(cfg.Planner, cfg.Proposer) {
			planSession = execSession
		} else if cfg.Planner != nil {
			planSession = NewPrefixSessionWithOptions(sysPrompt, string(ctrlRaw), cfg.MaxSourcePromptBytes, cfg.MaxSessionTurns, cfg.EnableHashlineEdits)
		}
		sum.Telemetry.PrefixSessionActive = true
	}

	// Day-0 zero-LLM knob discovery and multi-fidelity surrogate sweep before LLM Turn 0.
	if cfg.AutoDay0Tune != nil && *cfg.AutoDay0Tune && cfg.Adapter != nil && cfg.Verifier != nil && len(cfg.Cases) > 0 {
		knobs := patch.DiscoverKnobs(string(ctrlRaw))
		if len(knobs) > 0 {
			params := make(map[string][]string, len(knobs))
			for _, k := range knobs {
				if len(k.Values) > 1 {
					params[k.Name] = k.Values
				}
			}
			if len(params) > 0 {
				day0Trials := cfg.Day0MaxTrials
				if day0Trials <= 0 {
					day0Trials = 12
				}
				d0Start := time.Now()
				tr, terr := RunAutotune(TuneConfig{
					TemplatePath:    cfg.ControlPath,
					ControlPath:     cfg.ControlPath,
					Cases:           cfg.Cases,
					Space:           TuneSpace{Params: params, Strategy: "surrogate", MaxTrials: day0Trials},
					Adapter:         cfg.Adapter,
					T1Resident:      cfg.T1Resident,
					Verifier:        cfg.Verifier,
					MemoryStore:     cfg.MemoryStore,
					ArchSpec:        cfg.ArchSpec,
					MultiFidelity:   true,
					PromoteTopK:     maxInt(1, cfg.PromoteTopK),
					CacheFile:       cacheFile,
					OutputDir:       filepath.Join(outDir, "day0-tune"),
					SharedCacheRoot: sharedCache,
					Policy:          cfg.LintPolicy,
					CaseWeights:     cfg.CaseWeights,
					Seed:            cfg.Seed,
					SkipT0:          cfg.SkipT0,
					TimingMode:      cfg.TimingMode,
					FlushBytes:      cfg.FlushBytes,
					PairedProcs:     cfg.PairedProcs,
					PairedSample:    cfg.PairedSamples,
					Monitor:         cfg.Monitor,
					DeviceIndices:   cfg.DeviceIndices,
				})
				totalEvalMs += time.Since(d0Start).Milliseconds()
				if terr == nil && tr.TrialsRun > 0 {
					trCopy := tr
					sum.TuneReport = &trCopy
					sum.Telemetry.Day0TuneTrials = tr.TrialsRun
					sum.Telemetry.AutotuneTrials += tr.TrialsRun
					sum.Telemetry.ZeroLLMSteps++
					sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
					sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
					if tr.BestCandPath != "" && tr.BestGain > 0 {
						if bb, rerr := os.ReadFile(tr.BestCandPath); rerr == nil {
							bestSrc := string(bb)
							seenCanonical[CanonicalCodeHash(bestSrc)] = true
							for cid, bu := range tr.BestCaseBaselineUs {
								if _, exists := baselineUs[cid]; !exists && bu > 0 {
									baselineUs[cid] = bu
								}
							}
							rec := Candidate{
								ID:              "day0-best",
								ParentID:        "root",
								Family:          "day0-autotune",
								EpisodeID:       tr.BestEpisodeID,
								SourcePath:      tr.BestCandPath,
								Verdict:         "GAIN",
								SpeedupPct:      tr.BestGain,
								CaseLatenciesUs: tr.BestCaseLatenciesUs,
								CaseVerdicts:    tr.BestCaseVerdicts,
								Island:          0,
								Valid:           true,
							}
							arch.Record(rec, bestSrc)
							lastOutcomeLine = fmt.Sprintf("day0-best (day0-autotune): GAIN %.2f%%", tr.BestGain)
							if lh != nil {
								lh.Observe(ctx, rec, string(ctrlRaw), bestSrc, "", nil, &sum)
							}
						}
					}
				}
			}
		}
	}

	buildSnapshotLocked := func(iter int) loopSnapshot {
		var closed *memory.ClosedIndexReport
		var mixed []memory.MixedEffectHit
		if cfg.MemoryStore != nil {
			if c, err := cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ClosedOnly: true}); err == nil {
				closed = &c
			}
			if m, err := cfg.MemoryStore.FindMixedEffects(); err == nil {
				mixed = m
			}
		}
		rec := bandit.RecommendNext(arch, cfg.Cases, closed, mixed, headroomUs, cfg.AvailableFamilies)
		if rec.MixedEpisodeID != "" {
			bandit.MarkMixedAttempted(rec.MixedEpisodeID)
		}
		parentID := rec.ParentID
		var parentNode *Candidate
		if staged := arch.PopActiveStaged(); staged != nil {
			parentNode = staged
			parentID = staged.ID
		} else if esc := lh.SelectEscapeParent(arch); esc != nil {
			parentNode = esc
			parentID = esc.ID
		} else {
			parentNode = arch.byID[parentID]
			if parentNode == nil {
				parentNode = arch.SelectParent(iter)
			}
		}
		parentBytes := ctrlRaw
		if parentNode != nil {
			if b, rerr := os.ReadFile(parentNode.SourcePath); rerr == nil {
				parentBytes = b
			}
			parentID = parentNode.ID
		}
		ps := arch.PortfolioSummary(baselineUs)
		var pv *brief.PortfolioView
		if ps.PortfolioTotalUs > 0 {
			pv = &brief.PortfolioView{
				BaselineTotalUs:   ps.BaselineTotalUs,
				BestSingleTotalUs: ps.BestSingleTotalUs,
				PortfolioTotalUs:  ps.PortfolioTotalUs,
				PortfolioSpeedup:  ps.PortfolioSpeedup,
				LaggingCases:      ps.LaggingCases,
				PerCaseBestUs:     ps.PerCaseBestUs,
			}
		}
		bRep, _ := brief.Build(brief.Config{
			MemoryStore:          cfg.MemoryStore,
			KBStore:              cfg.KBStore,
			Portfolio:            pv,
			Directive:            &brief.Directive{ParentID: parentID, TargetCases: rec.TargetCases, Family: rec.Family, Rationale: rec.Rationale},
			ProfileSummary:       lastCandidateEvidence,
			ResourceDiffSummary:  lastResourceDiffSummary,
			NumericalDiagSummary: lastNumericalDiagSummary,
			HeadroomLines:        headroomLines,
			FailureDigests:       append([]string{}, failureDigests...),
			Query:                rec.Family + " " + cfg.ProfileSummary,
			MaxBytes:             cfg.MaxBriefBytes,
			AllowBatch:           cfg.BatchSize,
			AllowTuneSpace:       true,
			SkipKB:               true,
			SkipBaselineProfile:  true,
		})
		return loopSnapshot{
			iter:         iter,
			parentID:     parentID,
			parentSource: string(parentBytes),
			briefText:    bRep.Markdown,
			rec:          rec,
		}
	}

	compressDiag := func(rawTrace string) (string, []int) {
		if cfg.Verifier == nil || rawTrace == "" {
			return rawTrace, nil
		}
		if diag, derr := cfg.Verifier.ParseCompilerDiag(rawTrace, 8); derr == nil && diag.CompressedDigest != "" {
			var lines []int
			for _, e := range diag.Errors {
				if e.Line > 0 {
					lines = append(lines, e.Line)
				}
			}
			return diag.CompressedDigest, lines
		}
		return rawTrace, nil
	}

	recordPromptTokens := func(p ProposalResponse) {
		mu.Lock()
		defer mu.Unlock()
		if p.InputTokens > 0 {
			totalPromptTok += p.InputTokens
			if firstCallRecorded {
				warmPromptTok += p.InputTokens
				if p.CachedPromptTokens > 0 {
					warmCachedTok += p.CachedPromptTokens
				}
			}
			firstCallRecorded = true
			if firstExecRecorded {
				execWarmPromptTok += p.InputTokens
				if p.CachedPromptTokens > 0 {
					execWarmCachedTok += p.CachedPromptTokens
				}
			}
			firstExecRecorded = true
		}
		if p.CachedPromptTokens > 0 {
			totalCachedTok += p.CachedPromptTokens
		}
		if p.OutputTokens > 0 {
			totalOutputTok += p.OutputTokens
		}
		if p.TotalMs > 0 {
			totalLLMMs += p.TotalMs
		}
		if p.TokensPerSec > 0 {
			tpsSum += p.TokensPerSec
			tpsCnt++
		}
	}
	recordPlanTokens := func(pl ExecutionPlan) {
		mu.Lock()
		defer mu.Unlock()
		if pl.InputTokens > 0 {
			totalPromptTok += pl.InputTokens
			if firstCallRecorded {
				warmPromptTok += pl.InputTokens
				if pl.CachedPromptTokens > 0 {
					warmCachedTok += pl.CachedPromptTokens
				}
			}
			firstCallRecorded = true
		}
		if pl.CachedPromptTokens > 0 {
			totalCachedTok += pl.CachedPromptTokens
		}
		if pl.OutputTokens > 0 {
			totalOutputTok += pl.OutputTokens
		}
		if pl.TotalMs > 0 {
			totalLLMMs += pl.TotalMs
		}
		if pl.TokensPerSec > 0 {
			tpsSum += pl.TokensPerSec
			tpsCnt++
		}
	}

	recordFailureDigest := func(msg string) {
		mu.Lock()
		defer mu.Unlock()
		// v0.10: keep enough of the diagnostic for the model to act on (was 3 x 200 bytes).
		if len(msg) > 600 {
			msg = msg[:600]
		}
		failureDigests = append([]string{msg}, failureDigests...)
		if len(failureDigests) > 5 {
			failureDigests = failureDigests[:5]
		}
	}

	type evalOutcome struct {
		bestGainPct float64
		hadValid    bool
		hadDup      bool
		staged      bool
		summary     string
		err         error
	}

	evalProposal := func(snap loopSnapshot, subIdx int, prop ProposalResponse, stepInstr string, stagingTTL int, expectRes string) evalOutcome {
		var outcome evalOutcome
		items := []ProposalResponse{prop}
		if len(prop.Batch) > 0 {
			items = prop.Batch
		}
		for bIdx, item := range items {
			candTag := fmt.Sprintf("it%02d", snap.iter)
			if len(prop.Batch) > 0 {
				candTag = fmt.Sprintf("it%02d-b%d", snap.iter, subIdx+bIdx)
			}
			fam := item.Family
			if fam == "" {
				fam = snap.rec.Family
			}
			diagTrace := ""
			var lastBrokenSrc string
			var lastErrorLines []int
			curProp := item
			for repair := 0; repair <= cfg.MaxRepairAttempts; repair++ {
				if repair > 0 {
					sum.RepairTries++
					sum.Telemetry.LLMCalls++
					errWin := patch.ExtractErrorWindow(lastBrokenSrc, lastErrorLines, 8)
					rReq := ProposalRequest{
						Iteration:           snap.iter,
						RepairAttempt:       repair,
						ParentID:            snap.parentID,
						ParentSource:        snap.parentSource,
						BrokenSource:        lastBrokenSrc,
						ErrorWindow:         errWin,
						DiagnosticTrace:     diagTrace,
						StaticPrefix:        staticPrefix,
						Brief:               snap.briefText,
						MaxSourceBytes:      cfg.MaxSourcePromptBytes,
						TargetCases:         curProp.TargetCases,
						RecommendedFamily:   fam,
						AllowPatch:          true,
						PlanStepInstruction: stepInstr,
					}
					var repairDelta string
					if execSession != nil {
						repairDelta = FormatCompactDelta(DeltaInput{
							Iteration:           snap.iter,
							ParentID:            snap.parentID,
							Family:              fam,
							TargetCases:         curProp.TargetCases,
							LastOutcome:         lastOutcomeLine,
							GuardrailLine:       lastGuardrailLine,
							ActiveLessons:       lh.ActiveHint(),
							PlanStepInstruction: stepInstr,
							RepairAttempt:       repair,
							ErrorWindow:         errWin,
							DiagnosticTrace:     diagTrace,
						})
						rReq.Messages = execSession.SnapshotForTurn(repairDelta)
					}
					repaired, rerr := cfg.Proposer.Propose(ctx, rReq)
					recordPromptTokens(repaired)
					if rerr != nil {
						sum.Telemetry.FailedLLMCalls++
						recordFailureDigest("repair proposer error: " + rerr.Error())
						outcome.summary = "repair error"
						break
					}
					if execSession != nil {
						execSession.CommitTurn(fmt.Sprintf("it%02d repair#%d fam=%s", snap.iter, repair, fam), CompactAssistantJSON(repaired))
					}
					curProp = repaired
				}

				candSrc, autoRepCnt, merr := materializeProposal(snap.parentSource, lastBrokenSrc, curProp)
				if autoRepCnt > 0 {
					mu.Lock()
					sum.Telemetry.AutoRepairsApplied += autoRepCnt
					mu.Unlock()
				}
				if merr != nil {
					diagTrace = merr.Error()
					recordFailureDigest(diagTrace)
					continue
				}
				if gErr := checkSearchPatchGuard(snap.parentSource, candSrc, curProp, cfg); gErr != "" {
					lastBrokenSrc = candSrc
					diagTrace = "patch guard rejected candidate: " + gErr
					recordFailureDigest("guard: " + gErr)
					outcome.summary = "patch guard reject"
					continue
				}
				if ext != ".json" && ext != ".md" && ext != ".txt" {
					if berr := patch.CheckDelimiterBalance(candSrc); berr != nil {
						lastBrokenSrc = candSrc
						lastErrorLines = parseLineFromErr(berr.Error())
						diagTrace = berr.Error()
						recordFailureDigest("syntax: " + diagTrace)
						continue
					}
				}
				// Deterministic evolve-block / locked-region / entry-signature guard (0 ms, pre-compile).
				if lvs := patch.ValidateLockedRegions(snap.parentSource, candSrc, patch.LockPolicy{LockSignatures: cfg.LockKernelSignatures}); len(lvs) > 0 {
					mu.Lock()
					sum.Telemetry.LockRejects++
					mu.Unlock()
					lastBrokenSrc = candSrc
					msgs := make([]string, 0, len(lvs))
					for _, lv := range lvs {
						msgs = append(msgs, lv.Rule+": "+lv.Message)
					}
					diagTrace = "locked region violation: " + strings.Join(msgs, "; ")
					recordFailureDigest(diagTrace)
					outcome.summary = "lock reject: " + lvs[0].Rule
					continue
				}
				// Deterministic anti-trivial diff gate (comment/whitespace/rename no-op).
				if !cfg.SkipT0 && !cfg.DisableAntiTrivialGate {
					if tr := CheckTrivialDiff(snap.parentSource, candSrc); tr.Trivial {
						mu.Lock()
						sum.Telemetry.TrivialNoopRejects++
						mu.Unlock()
						diagTrace = fmt.Sprintf("trivial no-op rejected (%s): %s; alter memory access, tiling, control flow, or GPU primitives", tr.Reason, tr.Detail)
						recordFailureDigest(diagTrace)
						outcome.summary = "trivial reject: " + tr.Reason
						if repair == 0 && cfg.MaxRepairAttempts == 0 {
							break
						}
						continue
					}
				}
				// Check duplicate sources on BOTH initial and repair turns.
				// Use comment-stripping CanonicalCodeHash when T0 lint is active (real kernel mode);
				// when SkipT0 is set, fall back to exact arch.Seen so comment-configured synthetic adapters still work.
				canonHash := CanonicalCodeHash(candSrc)
				mu.Lock()
				dup := arch.Seen(candSrc) || (!cfg.SkipT0 && seenCanonical[canonHash])
				mu.Unlock()
				if dup {
					sum.Duplicates++
					outcome.hadDup = true
					if repair == 0 {
						outcome.summary = "duplicate source skipped"
						break
					}
					diagTrace = "repair produced an unchanged or already-seen source; emit a distinct edit that changes generated code"
					recordFailureDigest(diagTrace)
					continue
				}
				mu.Lock()
				seenCanonical[canonHash] = true
				mu.Unlock()

				if arch.Strategy == StrategyEvo && !cfg.SkipT0 {
					mu.Lock()
					novel, maxSim, _ := noveltyGate.Check(candSrc, noveltyArchive)
					if novel {
						noveltyArchive = append(noveltyArchive, candSrc)
					}
					mu.Unlock()
					if !novel {
						sum.Duplicates++
						diagTrace = fmt.Sprintf("novelty gate rejected candidate (jaccard similarity=%.2f)", maxSim)
						recordFailureDigest(diagTrace)
						outcome.summary = "novelty reject"
						continue
					}
				}
				if len(preflightIDs) > 0 {
					if _, perr := probeReg.Preflight(ctx, preflightIDs...); perr != nil {
						outcome.err = fmt.Errorf("host guard blocked GPU eval: %w", perr)
						return outcome
					}
				}

				candID := fmt.Sprintf("%s-r%d", candTag, repair)
				candPath := filepath.Join(outDir, candID+ext)
				if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
					outcome.err = err
					return outcome
				}

				// If proposal carries a TuneSpace, run zero-LLM-turn multi-fidelity autotune first!
				var synthesizedFromTune *funnel.ScreenReport
				if curProp.TuneSpace != nil && len(curProp.TuneSpace.Params) > 0 {
					tuneT0 := time.Now()
					tr, terr := RunAutotune(TuneConfig{
						TemplatePath:    candPath,
						ControlPath:     cfg.ControlPath,
						Cases:           cfg.Cases,
						Space:           *curProp.TuneSpace,
						Adapter:         cfg.Adapter,
						T1Resident:      cfg.T1Resident,
						Verifier:        cfg.Verifier,
						MemoryStore:     cfg.MemoryStore,
						ArchSpec:        cfg.ArchSpec,
						MultiFidelity:   true,
						PromoteTopK:     maxInt(1, cfg.PromoteTopK),
						CacheFile:       cacheFile,
						OutputDir:       filepath.Join(outDir, "tune-"+candID),
						SharedCacheRoot: sharedCache,
						Policy:          cfg.LintPolicy,
						CaseWeights:     cfg.CaseWeights,
						Seed:            cfg.Seed,
						SkipT0:          cfg.SkipT0,
						TimingMode:      cfg.TimingMode,
						FlushBytes:      cfg.FlushBytes,
						PairedProcs:     cfg.PairedProcs,
						PairedSample:    cfg.PairedSamples,
						Monitor:         cfg.Monitor,
						DeviceIndices:   cfg.DeviceIndices,
					})
					totalEvalMs += time.Since(tuneT0).Milliseconds()
					if terr == nil {
						if sum.TuneReport == nil || tr.BestGain > sum.TuneReport.BestGain {
							trCopy := tr
							sum.TuneReport = &trCopy
						}
						sum.Telemetry.AutotuneTrials += tr.TrialsRun
						sum.Telemetry.ZeroLLMEvals += tr.TrialsRun
						sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
						if tr.BestCandPath != "" {
							candPath = tr.BestCandPath
							if bb, rerr := os.ReadFile(candPath); rerr == nil {
								candSrc = string(bb)
							}
						}
						// Eliminate duplicate T2 run when autotune already verified the winner at T2.
						if tr.T2Verified > 0 && len(tr.BestVerdicts) > 0 {
							synthesizedFromTune = &funnel.ScreenReport{
								StageReached:    "T2",
								Passed:          tr.BestGain > 0,
								Verdicts:        tr.BestVerdicts,
								EpisodeRecorded: tr.BestEpisodeID,
							}
						}
					}
				}

				t0 := time.Now()
				var srep funnel.ScreenReport
				var serr error
				if synthesizedFromTune != nil {
					srep = *synthesizedFromTune
				} else {
					var earlyLam *float64
					// Only disable T1 early stopping when the proposal explicitly targets a strict subset of cases.
					isSubset := len(curProp.TargetCases) > 0 && len(curProp.TargetCases) < len(cfg.Cases)
					if !cfg.DisableEarlyStop && !(cfg.EnableAutoRouter && len(cfg.Cases) > 1) && !isSubset {
						lv := 0.5
						earlyLam = &lv
					}
					screenCfg := funnel.ScreenConfig{
						ControlPath:     cfg.ControlPath,
						CandidatePath:   candPath,
						Cases:           cfg.Cases,
						Adapter:         cfg.Adapter,
						T1Resident:      cfg.T1Resident,
						Verifier:        cfg.Verifier,
						MemoryStore:     cfg.MemoryStore,
						ArchSpec:        cfg.ArchSpec,
						EpisodeID:       "opt-" + candID,
						Family:          fam,
						CacheFile:       cacheFile,
						OutputDir:       filepath.Join(outDir, "screen-"+candID),
						SharedCacheRoot: sharedCache,
						SkipT0:          cfg.SkipT0,
						TimingMode:      cfg.TimingMode,
						FlushBytes:      cfg.FlushBytes,
						PairedProcs:     cfg.PairedProcs,
						PairedSamples:   cfg.PairedSamples,
						Monitor:         cfg.Monitor,
						DeviceIndex:     defaultDev,
						EarlyStopLambda: earlyLam,
						CaseWeights:     cfg.CaseWeights,
						Seed:            cfg.Seed,
						Policy:          cfg.LintPolicy,
						T1PruneMaxRegressionPct: func() float64 {
							if stagingTTL > 0 {
								return 0
							}
							return cfg.T1PruneMaxRegressionPct
						}(),
						T1PruneAuditRate: cfg.T1PruneAuditRate,
						AdaptiveT2:       cfg.AdaptiveT2 || (cfg.EnableLongHorizon && snap.parentID != "root"),
					}
					_, serr = sched.Submit(ctx, scheduler.WorkItem{
						ID:         candID,
						CampaignID: campaignID,
						Kind:       scheduler.ResourceGPU,
						Slot:       fmt.Sprintf("slot-%d", defaultDev),
						Preflight:  preflightIDs,
						Execute: func(_ context.Context) error {
							var ferr error
							srep, ferr = funnel.RunScreen(screenCfg)
							return ferr
						},
					})
					totalEvalMs += time.Since(t0).Milliseconds()
					if serr != nil {
						if len(preflightIDs) > 0 && strings.Contains(serr.Error(), "preflight probe") {
							outcome.err = fmt.Errorf("host guard blocked GPU eval: %w", serr)
							return outcome
						}
						lastBrokenSrc = candSrc
						var eLines []int
						diagTrace, eLines = compressDiag(serr.Error())
						lastErrorLines = eLines
						recordFailureDigest(diagTrace)
						continue
					}
					sum.Telemetry.CandidatesEvaluated++
					mu.Lock()
					sum.Telemetry.T1PrunedT2Skips += srep.PromotionStats.T1RegressionPruned
					sum.Telemetry.T2ProcsSaved += srep.PromotionStats.T2ProcsSaved
					if len(srep.RooflineReports) > 0 {
						for _, rf := range srep.RooflineReports {
							if rf.RooflinePct > sum.Telemetry.BestRooflinePct {
								sum.Telemetry.BestRooflinePct = rf.RooflinePct
							}
						}
					}
					mu.Unlock()
				}
				if repair == 0 {
					mu.Lock()
					firstTryAttempts++
					if srep.Passed {
						firstTryValid++
					}
					mu.Unlock()
				}
				wall := time.Since(t0).Seconds()

				gainPct, verdict := weightedVerdictGain(srep.Verdicts, cfg.CaseWeights)
				caseLats, caseVerds, caseBases := extractCaseMetrics(srep.Verdicts)
				if len(srep.Verdicts) == 0 {
					switch srep.ErrorStage {
					case "compile":
						verdict = "COMPILE_ERROR"
					case "sanitizer":
						verdict = "SANITIZER_ERROR"
					case "check":
						verdict = "INCORRECT"
					case "oracle":
						verdict = "INCORRECT_ORACLE"
					case "identical_binary":
						verdict = "UNCHANGED_BINARY"
					default:
						verdict = "REJECTED_" + srep.StageReached
					}
				}
				if srep.ErrorStage == "identical_binary" {
					mu.Lock()
					sum.Telemetry.IdenticalBinarySkips++
					mu.Unlock()
					recordFailureDigest(candID + ": " + srep.Reason)
				}
				// Per-candidate evidence for the next brief: per-case outcome + optional profile.
				if len(srep.Verdicts) > 0 {
					line := fmt.Sprintf("%s (%s): total %+.2f%%", candID, verdict, -gainPct)
					for _, v := range srep.Verdicts {
						if v.MeanReductionPct != nil {
							line += fmt.Sprintf("; case %v %s %+.1f%%", v.Case, v.Verdict, -*v.MeanReductionPct)
						} else {
							line += fmt.Sprintf("; case %v %s", v.Case, v.Verdict)
						}
					}
					line += " (latency change, negative = faster)"
					if len(cfg.ProfileCmd) > 0 && srep.ErrorStage == "" && len(cfg.Cases) > 0 && ((srep.Passed && gainPct > 0) || sum.Telemetry.ProfileRuns <= 1) {
						shouldProfile := true
						if cfg.EnableProfileClustering && sum.Telemetry.ProfileRuns > 1 {
							mu.Lock()
							shouldProfile = shouldProfileCandidateByCluster(arch, candID, gainPct, srep.CompilerDiag, 3)
							mu.Unlock()
						}
						if shouldProfile {
							if prof := runProfileCmd(ctx, cfg.ProfileCmd, candPath, cfg.Cases[0], sourceCacheDir(candPath)); prof != "" {
								line += "\nprofile: " + prof
								mu.Lock()
								sum.Telemetry.ProfileRuns++
								mu.Unlock()
							}
						}
					}
					mu.Lock()
					lastCandidateEvidence = line
					mu.Unlock()
				}
				valid := srep.Passed
				if valid {
					outcome.hadValid = true
					if gainPct > outcome.bestGainPct {
						outcome.bestGainPct = gainPct
					}
				}
				outcome.summary = fmt.Sprintf("%s (%s): %s %.2f%%", candID, fam, verdict, gainPct)
				mu.Lock()
				lastOutcomeLine = outcome.summary
				if len(caseLats) > 0 {
					var parts []string
					for _, cid := range cfg.Cases {
						if v, ok := caseLats[cid]; ok {
							parts = append(parts, fmt.Sprintf("%d:%.0f", cid, v))
						}
					}
					if len(parts) > 0 {
						lastOutcomeLine += " [" + strings.Join(parts, " ") + "us]"
					}
				}
				if verdict == "REGRESSION" || verdict == "INCORRECT" || verdict == "COMPILE_ERROR" {
					lastGuardrailLine = fmt.Sprintf("avoid %s (%s)", fam, verdict)
				}
				mu.Unlock()
				speedupRatio := 1.0
				if valid && gainPct < 100.0 {
					speedupRatio = 100.0 / (100.0 - gainPct)
				}

				featX := curProp.FeatureX
				featY := curProp.FeatureY
				if featX == 0 && srep.CompilerDiag != nil && srep.CompilerDiag.MaxRegistersPerThread != nil {
					featX = int(*srep.CompilerDiag.MaxRegistersPerThread / 32)
				}
				if featY == 0 && gainPct != 0 {
					featY = int(gainPct / 5.0)
				}

				mu.Lock()
				if srep.ResourceDiff != nil && srep.ResourceDiff.Summary != "" {
					lastResourceDiffSummary = srep.ResourceDiff.Summary
				}
				if srep.NumericalDiag != nil && srep.NumericalDiag.Summary != "" {
					lastNumericalDiagSummary = srep.NumericalDiag.Category + ": " + srep.NumericalDiag.Summary
				}
				for cid, bu := range caseBases {
					if _, exists := baselineUs[cid]; !exists && bu > 0 {
						baselineUs[cid] = bu
					}
				}
				anomalyAudit := false
				for _, v := range srep.Verdicts {
					if v.AnomalySpeedupAudit {
						anomalyAudit = true
						break
					}
				}
				libEffPct := 0.0
				if len(cfg.LibEffBaselineUs) > 0 && len(caseLats) > 0 {
					var baseSum, candSum float64
					for cid, lat := range caseLats {
						if b, ok := cfg.LibEffBaselineUs[cid]; ok && b > 0 && lat > 0 {
							baseSum += b
							candSum += lat
						}
					}
					if baseSum > 0 && candSum > 0 {
						libEffPct = (baseSum / candSum) * 100.0
					}
				}
				candRegs, candSmem := 0, 0
				if srep.CompilerDiag != nil {
					if srep.CompilerDiag.MaxRegistersPerThread != nil {
						candRegs = int(*srep.CompilerDiag.MaxRegistersPerThread)
					}
					for _, gr := range srep.CompilerDiag.GenericResources {
						if int(gr.SmemBytes) > candSmem {
							candSmem = int(gr.SmemBytes)
						}
					}
				}
				candRec := Candidate{
					ID:              candID,
					ParentID:        snap.parentID,
					Family:          fam,
					EpisodeID:       srep.EpisodeRecorded,
					SourcePath:      candPath,
					Verdict:         verdict,
					SpeedupPct:      gainPct,
					CaseLatenciesUs: caseLats,
					CaseVerdicts:    caseVerds,
					FeatureX:        featX,
					FeatureY:        featY,
					Island:          snap.iter % maxInt(1, arch.NumIslands),
					Valid:           valid,
					AnomalyAudit:    anomalyAudit,
					LibEffPct:       libEffPct,
					RooflineRho:     cfg.RooflineRho,
					RegsPerThread:   candRegs,
					SMemBytes:       candSmem,
				}
				arch.Record(candRec, candSrc)
				if lh != nil {
					lh.Observe(ctx, candRec, snap.parentSource, candSrc, srep.ErrorStage, srep.CompilerDiag, &sum)
				}
				if cfg.Store != nil {
					_ = cfg.Store.UpsertSearchNode(ctx, store.SearchNodeRecord{
						CampaignID: campaignID,
						NodeID:     candRec.ID,
						ParentID:   candRec.ParentID,
						IslandID:   candRec.Island,
						Family:     candRec.Family,
						Strategy:   string(arch.Strategy),
						CodeHash:   candRec.SourceHash,
						CodeLen:    len(candSrc),
						SpeedupPct: candRec.SpeedupPct,
						Valid:      candRec.Valid,
					})
				}
				if valid && gainPct > 0 && arch.PromoteStagedParent(snap.parentID) {
					sum.Telemetry.StagedPromotions++
				} else if !valid && stagingTTL > 0 && isStageableVerdict(verdict) {
					maxReg := cfg.MaxStagingRegressionPct
					if maxReg <= 0 {
						maxReg = 10.0
					}
					if gainPct >= -maxReg {
						resOK, resImproved := checkStagingResourceExpect(srep.ResourceDiff, expectRes)
						if resOK {
							if arch.StageCandidate(candID, stagingTTL, verdict, resImproved) {
								sum.Telemetry.StagedCandidates++
								outcome.staged = true
							}
						}
					}
				}
				bandit.Observe(fam, gainPct, valid && gainPct > 0)
				if archPath != "" {
					_ = arch.Save(archPath)
					_ = bandit.Save(banditPath)
				}
				mu.Unlock()

				points = append(points, CostPoint{
					ID:           candID,
					Speedup:      speedupRatio,
					TotalCostUSD: curProp.CostUSD + wall*cfg.GPUCostPerSecUSD,
					GPUSec:       wall,
					WallSec:      wall,
					InputTokens:  curProp.InputTokens,
					OutputTokens: curProp.OutputTokens,
					Valid:        valid,
				})

				// Zero-LLM-turn orthogonal winner crossover (A ⊕ B).
				if cfg.EnableCrossover && valid && gainPct > 0 {
					var bestPartner *Candidate
					mu.Lock()
					for _, other := range arch.All {
						if other == nil || !other.Valid || other.ID == "root" || other.ID == candID {
							continue
						}
						if other.Family == fam || other.SpeedupPct <= 0 {
							continue
						}
						key := pairKey(candID, other.ID)
						if triedCrossovers[key] {
							continue
						}
						if bestPartner == nil || other.SpeedupPct > bestPartner.SpeedupPct {
							bestPartner = other
						}
					}
					if bestPartner != nil {
						triedCrossovers[pairKey(candID, bestPartner.ID)] = true
					}
					mu.Unlock()

					if bestPartner != nil {
						if partnerBytes, rerr := os.ReadFile(bestPartner.SourcePath); rerr == nil {
							if merged, ok, _ := patch.RecombineDiffs(string(ctrlRaw), candSrc, string(partnerBytes)); ok {
								if !cfg.SkipT0 {
									if gErr := tools.CheckProtectedDiff(string(ctrlRaw), merged, cfg.ProtectedPatterns); gErr != "" {
										continue
									}
								}
								mu.Lock()
								seen := arch.Seen(merged)
								mu.Unlock()
								if !seen {
									xID := fmt.Sprintf("x-%s-%s", candID, bestPartner.ID)
									xPath := filepath.Join(outDir, xID+ext)
									if werr := os.WriteFile(xPath, []byte(merged), 0o644); werr == nil {
										sum.Telemetry.CrossoverAttempts++
										sum.Telemetry.ZeroLLMEvals++
										xT0 := time.Now()
										xrep, xerr := funnel.RunScreen(funnel.ScreenConfig{
											ControlPath:     cfg.ControlPath,
											CandidatePath:   xPath,
											Cases:           cfg.Cases,
											Adapter:         cfg.Adapter,
											T1Resident:      cfg.T1Resident,
											Verifier:        cfg.Verifier,
											MemoryStore:     cfg.MemoryStore,
											ArchSpec:        cfg.ArchSpec,
											EpisodeID:       "opt-" + xID,
											Family:          fam + "+" + bestPartner.Family,
											CacheFile:       cacheFile,
											OutputDir:       filepath.Join(outDir, "screen-"+xID),
											SharedCacheRoot: sharedCache,
											SkipT0:          cfg.SkipT0,
											TimingMode:      cfg.TimingMode,
											FlushBytes:      cfg.FlushBytes,
											PairedProcs:     cfg.PairedProcs,
											PairedSamples:   cfg.PairedSamples,
											Monitor:         cfg.Monitor,
											DeviceIndex:     defaultDev,
											CaseWeights:     cfg.CaseWeights,
											Seed:            cfg.Seed,
											Policy:                  cfg.LintPolicy,
											T1PruneMaxRegressionPct: cfg.T1PruneMaxRegressionPct,
											T1PruneAuditRate:        cfg.T1PruneAuditRate,
											AdaptiveT2:              true,
										})
										totalEvalMs += time.Since(xT0).Milliseconds()
										if xerr == nil {
											sum.Telemetry.CandidatesEvaluated++
											xg, xv := weightedVerdictGain(xrep.Verdicts, cfg.CaseWeights)
											xLats, xVerds, _ := extractCaseMetrics(xrep.Verdicts)
											mu.Lock()
											arch.Record(Candidate{
												ID:              xID,
												ParentID:        candID,
												Family:          fam + "+" + bestPartner.Family,
												EpisodeID:       xrep.EpisodeRecorded,
												SourcePath:      xPath,
												Verdict:         xv,
												SpeedupPct:      xg,
												CaseLatenciesUs: xLats,
												CaseVerdicts:    xVerds,
												FeatureX:        featX,
												FeatureY:        int(xg / 5.0),
												Island:          snap.iter % maxInt(1, arch.NumIslands),
												Valid:           xrep.Passed,
											}, merged)
											if xrep.Passed && xg > gainPct && xg > bestPartner.SpeedupPct {
												sum.Telemetry.CrossoverWins++
												bandit.Observe(fam+"+"+bestPartner.Family, xg, true)
											}
											if archPath != "" {
												_ = arch.Save(archPath)
												_ = bandit.Save(banditPath)
											}
											mu.Unlock()
										}
									}
								}
							}
						}
					}
				}

				// Periodic RSI self-evolution: dream -> gate (outside $HOME) -> apply.
				episodesSinceDream++
				if cfg.MemoryStore != nil && cfg.RSIDreamInterval > 0 && episodesSinceDream >= cfg.RSIDreamInterval {
					episodesSinceDream = 0
					runID := fmt.Sprintf("auto-%d", time.Now().UTC().UnixNano())
					if dr, derr := rsi.Dream(cfg.MemoryStore, runID, rsi.DeterministicSynthesizer); derr == nil {
						if gr, gerr := rsi.RunGate(cfg.MemoryStore, rsi.GateConfig{
							RunID:      runID,
							StagingDir: dr.StagingDir,
						}); gerr == nil && gr.Passed {
							if aerr := rsi.Apply(cfg.MemoryStore, runID); aerr == nil {
								sum.Telemetry.RSIGatesPassed++
							}
						}
					}
				}

				if srep.ErrorStage == "compile" || srep.ErrorStage == "sanitizer" || srep.ErrorStage == "check" || srep.ErrorStage == "oracle" {
					lastBrokenSrc = candSrc
					raw := srep.DiagnosticTrace
					if raw == "" {
						raw = srep.Reason
					}
					var eLines []int
					diagTrace, eLines = compressDiag(raw)
					lastErrorLines = eLines
					if srep.NumericalDiag != nil && srep.NumericalDiag.Summary != "" {
						diagTrace += "\nnumerical_diag[" + srep.NumericalDiag.Category + "]: " + srep.NumericalDiag.Summary
						if len(srep.NumericalDiag.Hints) > 0 {
							diagTrace += "\nhint: " + srep.NumericalDiag.Hints[0]
						}
					}
					if srep.ResourceDiff != nil && srep.ResourceDiff.Summary != "" {
						diagTrace += "\nresource_diff: " + srep.ResourceDiff.Summary
					}
					recordFailureDigest(srep.ErrorStage + ": " + diagTrace)
					continue
				}
				break
			}
		}
		return outcome
	}

	// Execute selected orchestrator mode: plan-execute (optionally pipelined), pipelined, or sequential.
	if orchMode == "plan-execute" && cfg.Planner != nil {
		var planQueue []PlanStep
		var planHistory []string
		consecFails := 0
		consecPlanFails := 0
		planCooldown := 0
		prevBestGainPct := 0.0
		replanReason := "initial plan"
		evalsCompleted := 0
		maxAttempts := cfg.Budget * 3

		type prefetchedExec struct {
			step  PlanStep
			delta string
			prop  ProposalResponse
			err   error
			dur   time.Duration
		}
		var pendingPrefetch chan prefetchedExec
		var pendingPrefetchCancel context.CancelFunc
		var pendingStepID string

		makeExecReq := func(iter int, snap loopSnapshot, step PlanStep, stepInstr string) (ProposalRequest, string) {
			tCases := step.TargetCases
			if len(tCases) == 0 {
				tCases = snap.rec.TargetCases
			}
			fam := step.Family
			if fam == "" {
				fam = snap.rec.Family
			}
			req := ProposalRequest{
				Iteration:           iter,
				ParentID:            snap.parentID,
				ParentSource:        snap.parentSource,
				StaticPrefix:        staticPrefix,
				Brief:               snap.briefText,
				MaxSourceBytes:      cfg.MaxSourcePromptBytes,
				TargetCases:         tCases,
				RecommendedFamily:   fam,
				AllowPatch:          true,
				AllowBatch:          cfg.BatchSize,
				AllowTuneSpace:      true,
				PlanStepInstruction: stepInstr,
			}
			var delta string
			if execSession != nil {
				mu.Lock()
				lo, gl := lastOutcomeLine, lastGuardrailLine
				mu.Unlock()
				pSync := execSession.SyncParent(snap.parentID, snap.parentSource)
				delta = FormatCompactDelta(DeltaInput{
					Iteration:           iter,
					ParentID:            snap.parentID,
					Family:              fam,
					TargetCases:         tCases,
					LastOutcome:         lo,
					GuardrailLine:       gl,
					ParentSync:          pSync,
					ActiveLessons:       lh.ActiveHint(),
					PlanStepInstruction: stepInstr,
				})
				req.Messages = execSession.SnapshotForTurn(delta)
			}
			return req, delta
		}

		for attempt := 0; attempt < maxAttempts && evalsCompleted < cfg.Budget; attempt++ {
			if ctx.Err() != nil {
				break
			}
			if len(planQueue) == 0 && planCooldown == 0 {
				mu.Lock()
				psnap := buildSnapshotLocked(evalsCompleted)
				lo, gl := lastOutcomeLine, lastGuardrailLine
				mu.Unlock()
				preq := ProposalRequest{
					Iteration:         evalsCompleted,
					ParentID:          psnap.parentID,
					ParentSource:      psnap.parentSource,
					StaticPrefix:      staticPrefix,
					Brief:             psnap.briefText,
					MaxSourceBytes:    cfg.MaxSourcePromptBytes,
					TargetCases:       psnap.rec.TargetCases,
					RecommendedFamily: psnap.rec.Family,
				}
				var planDelta string
				if planSession != nil {
					pSync := planSession.SyncParent(psnap.parentID, psnap.parentSource)
					planDelta = FormatCompactDelta(DeltaInput{
						Iteration:     evalsCompleted,
						ParentID:      psnap.parentID,
						LastOutcome:   lo,
						GuardrailLine: gl,
						ParentSync:    pSync,
						ActiveLessons: lh.ActiveHint(),
						ReplanReason:  replanReason,
						PlanHorizon:   cfg.PlanHorizon,
						IsPlanTurn:    true,
					})
					preq.Messages = planSession.SnapshotForTurn(planDelta)
				}
				sum.Telemetry.LLMCalls++
				sum.Telemetry.PlannerCalls++
				if evalsCompleted > 0 {
					sum.Telemetry.ReplanCount++
				}
				plan, perr := cfg.Planner.Plan(ctx, preq, cfg.PlanHorizon, replanReason, planHistory)
				recordPlanTokens(plan)
				if perr != nil {
					sum.Telemetry.FailedLLMCalls++
					consecPlanFails++
					shift := consecPlanFails - 1
					if shift > 3 {
						shift = 3
					}
					planCooldown = 1 << shift
					if planCooldown > 8 {
						planCooldown = 8
					}
					recordFailureDigest("planner error: " + perr.Error())
					replanReason = "previous planner call failed"
					continue
				}
				consecPlanFails = 0
				if planSession != nil {
					planSession.CommitTurn(planDelta, CompactPlanJSON(plan))
				}
				planQueue = append(planQueue, plan.Steps...)
				replanReason = "plan horizon exhausted"
				consecFails = 0
				if len(planQueue) == 0 {
					continue
				}
			}

			var step PlanStep
			if len(planQueue) > 0 {
				step = planQueue[0]
				planQueue = planQueue[1:]
			} else {
				// Fallback to direct Executor step while Planner is cooling down or disabled after repeated failures.
				if planCooldown > 0 {
					planCooldown--
				}
				step = PlanStep{StepID: fmt.Sprintf("fb%d", evalsCompleted+1), Hypothesis: "direct executor fallback"}
			}
			stepInstr := FormatStepInstruction(step)
			mu.Lock()
			snap := buildSnapshotLocked(evalsCompleted)
			mu.Unlock()
			tCases := step.TargetCases
			if len(tCases) == 0 {
				tCases = snap.rec.TargetCases
			}
			fam := step.Family
			if fam == "" {
				fam = snap.rec.Family
			}

			// Zero-LLM PlanStep: run autotune directly with 0 Executor LLM calls.
			if step.ParamSpace != nil && len(step.ParamSpace.Params) > 0 && (step.ZeroLLM || strings.TrimSpace(step.Instruction) == "") {
				sum.Telemetry.ZeroLLMSteps++
				prop := ProposalResponse{
					Family:      fam,
					Hypothesis:  step.Hypothesis,
					TargetCases: tCases,
					TuneSpace:   step.ParamSpace,
				}
				out := evalProposal(snap, 0, prop, stepInstr, step.StagingTTL, step.ExpectResourceDelta)
				if out.err != nil {
					return sum, out.err
				}
				evalsCompleted++
				sum.IterationsRun++
				if out.summary != "" {
					planHistory = append(planHistory, fmt.Sprintf("%s -> %s", step.StepID, out.summary))
				}
				if out.hadValid && out.bestGainPct > 0 {
					consecFails = 0
					deltaGain := out.bestGainPct - prevBestGainPct
					if out.bestGainPct > prevBestGainPct {
						prevBestGainPct = out.bestGainPct
					}
					if deltaGain >= cfg.ReplanOnGainPct {
						planQueue = nil
						replanReason = fmt.Sprintf("breakthrough +%.2f%% delta (%.2f%% total) on %s; re-plan from new winner", deltaGain, out.bestGainPct, step.StepID)
					}
				} else if out.staged {
					consecFails = 0
				} else {
					consecFails++
					if consecFails >= cfg.ReplanAfterFailures {
						planQueue = nil
						replanReason = fmt.Sprintf("%d consecutive non-gain/duplicate steps", consecFails)
					}
				}
				continue
			}

			// Obtain Executor proposal (consume prefetched result when available).
			var prop ProposalResponse
			var perr error
			var execDelta string
			if pendingPrefetch != nil && pendingStepID == step.StepID {
				pf := <-pendingPrefetch
				if pendingPrefetchCancel != nil {
					pendingPrefetchCancel()
					pendingPrefetchCancel = nil
				}
				pendingPrefetch = nil
				pendingStepID = ""
				prop, perr, execDelta = pf.prop, pf.err, pf.delta
			} else {
				if pendingPrefetch != nil {
					if pendingPrefetchCancel != nil {
						pendingPrefetchCancel()
						pendingPrefetchCancel = nil
						sum.Telemetry.SpeculativeCancels++
					}
					pf := <-pendingPrefetch
					pendingPrefetch = nil
					pendingStepID = ""
					sum.Telemetry.LLMCalls++
					sum.Telemetry.ExecutorCalls++
					recordPromptTokens(pf.prop)
					if pf.err != nil {
						sum.Telemetry.FailedLLMCalls++
					}
				}
				var req ProposalRequest
				req, execDelta = makeExecReq(evalsCompleted, snap, step, stepInstr)
				sum.Telemetry.LLMCalls++
				sum.Telemetry.ExecutorCalls++
				prop, perr = cfg.Proposer.Propose(ctx, req)
				recordPromptTokens(prop)
			}
			if perr != nil {
				sum.Telemetry.FailedLLMCalls++
				recordFailureDigest("executor error: " + perr.Error())
				planHistory = append(planHistory, fmt.Sprintf("%s: executor error (%s)", step.StepID, perr.Error()))
				consecFails++
				if consecFails >= cfg.ReplanAfterFailures {
					planQueue = nil
					replanReason = fmt.Sprintf("%d consecutive failures", consecFails)
				}
				continue
			}
			if execSession != nil {
				execSession.CommitTurn(execDelta, CompactAssistantJSON(prop))
			}
			if prop.Family == "" && step.Family != "" {
				prop.Family = step.Family
			}
			if len(prop.TargetCases) == 0 && len(step.TargetCases) > 0 {
				prop.TargetCases = step.TargetCases
			}
			if prop.TuneSpace == nil && step.ParamSpace != nil && len(step.ParamSpace.Params) > 0 {
				prop.TuneSpace = step.ParamSpace
			}

			// Pipelined Plan-Execute: prefetch next step's Executor call in parallel with GPU eval of current step.
			var prefetchStart time.Time
			if cfg.PrefetchDepth >= 1 && evalsCompleted+1 < cfg.Budget && len(planQueue) > 0 {
				nextStep := planQueue[0]
				if !(nextStep.ParamSpace != nil && len(nextStep.ParamSpace.Params) > 0 && (nextStep.ZeroLLM || strings.TrimSpace(nextStep.Instruction) == "")) {
					mu.Lock()
					nsnap := buildSnapshotLocked(evalsCompleted + 1)
					mu.Unlock()
					nreq, ndelta := makeExecReq(evalsCompleted+1, nsnap, nextStep, FormatStepInstruction(nextStep))
					ch := make(chan prefetchedExec, 1)
					pfCtx, pfCancel := context.WithCancel(ctx)
					pendingPrefetch = ch
					pendingPrefetchCancel = pfCancel
					pendingStepID = nextStep.StepID
					prefetchStart = time.Now()
					go func(st PlanStep, req ProposalRequest, delta string) {
						t0 := time.Now()
						p, err := cfg.Proposer.Propose(pfCtx, req)
						ch <- prefetchedExec{step: st, delta: delta, prop: p, err: err, dur: time.Since(t0)}
					}(nextStep, nreq, ndelta)
				}
			}

			evalT0 := time.Now()
			out := evalProposal(snap, 0, prop, stepInstr, step.StagingTTL, step.ExpectResourceDelta)
			evalDur := time.Since(evalT0)
			if out.err != nil {
				if pendingPrefetch != nil {
					if pendingPrefetchCancel != nil {
						pendingPrefetchCancel()
						pendingPrefetchCancel = nil
						sum.Telemetry.SpeculativeCancels++
					}
					<-pendingPrefetch
					pendingPrefetch = nil
				}
				return sum, out.err
			}
			evalsCompleted++
			sum.IterationsRun++
			if out.summary != "" {
				planHistory = append(planHistory, fmt.Sprintf("%s -> %s", step.StepID, out.summary))
			}
			needReplan := false
			if out.hadValid && out.bestGainPct > 0 {
				consecFails = 0
				deltaGain := out.bestGainPct - prevBestGainPct
				if out.bestGainPct > prevBestGainPct {
					prevBestGainPct = out.bestGainPct
				}
				if deltaGain >= cfg.ReplanOnGainPct {
					planQueue = nil
					replanReason = fmt.Sprintf("breakthrough +%.2f%% delta (%.2f%% total) on %s; re-plan from new winner", deltaGain, out.bestGainPct, step.StepID)
					needReplan = true
				}
			} else if out.staged {
				consecFails = 0
			} else {
				consecFails++
				if consecFails >= cfg.ReplanAfterFailures {
					planQueue = nil
					replanReason = fmt.Sprintf("%d consecutive non-gain/duplicate steps", consecFails)
					needReplan = true
				}
			}
			if pendingPrefetch != nil {
				if needReplan {
					// Cancel discarded speculative prefetch immediately instead of waiting on a slow LLM.
					if pendingPrefetchCancel != nil {
						pendingPrefetchCancel()
						pendingPrefetchCancel = nil
						sum.Telemetry.SpeculativeCancels++
					}
					pf := <-pendingPrefetch
					pendingPrefetch = nil
					pendingStepID = ""
					sum.Telemetry.LLMCalls++
					sum.Telemetry.ExecutorCalls++
					recordPromptTokens(pf.prop)
					if pf.err != nil {
						sum.Telemetry.FailedLLMCalls++
					}
				} else {
					pf := <-pendingPrefetch
					if pendingPrefetchCancel != nil {
						pendingPrefetchCancel()
						pendingPrefetchCancel = nil
					}
					pendingPrefetch = nil
					pendingStepID = ""
					sum.Telemetry.LLMCalls++
					sum.Telemetry.ExecutorCalls++
					recordPromptTokens(pf.prop)
					if !prefetchStart.IsZero() {
						saved := pf.dur
						if evalDur < saved {
							saved = evalDur
						}
						sum.Telemetry.OverlapSavedMs += saved.Milliseconds()
					}
					// Put prefetched result into a tiny ready slot by re-sending immediately into a closed 1-buf chan.
					ready := make(chan prefetchedExec, 1)
					ready <- pf
					pendingPrefetch = ready
					pendingStepID = pf.step.StepID
				}
			}
		}
		if pendingPrefetch != nil {
			if pendingPrefetchCancel != nil {
				pendingPrefetchCancel()
				pendingPrefetchCancel = nil
			}
			pf := <-pendingPrefetch
			pendingPrefetch = nil
			sum.Telemetry.LLMCalls++
			sum.Telemetry.ExecutorCalls++
			recordPromptTokens(pf.prop)
			if pf.err != nil {
				sum.Telemetry.FailedLLMCalls++
			}
		}
	} else if (orchMode == "pipelined" || (orchMode == "auto" && cfg.PrefetchDepth >= 1)) && cfg.Budget > 1 {
		// Exact-1-step overlap: cap=PrefetchDepth-1 keeps LLM N+1 overlapping eval N
		// while blocking LLM N+2 until eval N updates the archive.
		depth := cfg.PrefetchDepth
		if depth < 1 {
			depth = 1
		}
		type pfItem struct {
			prefetchedItem
			delta string
		}
		ch := make(chan pfItem, maxInt(0, depth-1))
		pctx, pcancel := context.WithCancel(ctx)
		defer pcancel()
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer close(ch)
			for iter := 0; iter < cfg.Budget; iter++ {
				if pctx.Err() != nil {
					return
				}
				mu.Lock()
				snap := buildSnapshotLocked(iter)
				lo, gl := lastOutcomeLine, lastGuardrailLine
				mu.Unlock()
				req := ProposalRequest{
					Iteration:         iter,
					ParentID:          snap.parentID,
					ParentSource:      snap.parentSource,
					StaticPrefix:      staticPrefix,
					Brief:             snap.briefText,
					MaxSourceBytes:    cfg.MaxSourcePromptBytes,
					TargetCases:       snap.rec.TargetCases,
					RecommendedFamily: snap.rec.Family,
					AllowPatch:        true,
					AllowBatch:        cfg.BatchSize,
					AllowTuneSpace:    true,
				}
				var delta string
				if execSession != nil {
					pSync := execSession.SyncParent(snap.parentID, snap.parentSource)
					delta = FormatCompactDelta(DeltaInput{
						Iteration:     iter,
						ParentID:      snap.parentID,
						Family:        snap.rec.Family,
						TargetCases:   snap.rec.TargetCases,
						LastOutcome:   lo,
						GuardrailLine: gl,
						ParentSync:    pSync,
						ActiveLessons: lh.ActiveHint(),
					})
					req.Messages = execSession.SnapshotForTurn(delta)
				}
				t0 := time.Now()
				prop, perr := cfg.Proposer.Propose(pctx, req)
				dur := time.Since(t0)
				select {
				case ch <- pfItem{prefetchedItem: prefetchedItem{snap: snap, prop: prop, err: perr, dur: dur}, delta: delta}:
				case <-pctx.Done():
					return
				}
			}
		}()

		prevEvalDone := false
		for {
			waitStart := time.Now()
			item, ok := <-ch
			waited := time.Since(waitStart)
			if !ok {
				break
			}
			sum.Telemetry.LLMCalls++
			sum.Telemetry.ExecutorCalls++
			recordPromptTokens(item.prop)
			if item.err != nil {
				sum.Telemetry.FailedLLMCalls++
				recordFailureDigest("proposer error: " + item.err.Error())
				continue
			}
			if execSession != nil {
				execSession.CommitTurn(item.delta, CompactAssistantJSON(item.prop))
			}
			if prevEvalDone && item.dur > waited {
				sum.Telemetry.OverlapSavedMs += (item.dur - waited).Milliseconds()
			}
			if out := evalProposal(item.snap, 0, item.prop, "", 0, ""); out.err != nil {
				pcancel()
				wg.Wait()
				return sum, out.err
			}
			prevEvalDone = true
			sum.IterationsRun++
		}
		wg.Wait()
	} else {
		for iter := 0; iter < cfg.Budget; iter++ {
			mu.Lock()
			snap := buildSnapshotLocked(iter)
			lo, gl := lastOutcomeLine, lastGuardrailLine
			mu.Unlock()
			req := ProposalRequest{
				Iteration:         iter,
				ParentID:          snap.parentID,
				ParentSource:      snap.parentSource,
				StaticPrefix:      staticPrefix,
				Brief:             snap.briefText,
				MaxSourceBytes:    cfg.MaxSourcePromptBytes,
				TargetCases:       snap.rec.TargetCases,
				RecommendedFamily: snap.rec.Family,
				AllowPatch:        true,
				AllowBatch:        cfg.BatchSize,
				AllowTuneSpace:    true,
			}
			var delta string
			if execSession != nil {
				delta = FormatCompactDelta(DeltaInput{
					Iteration:     iter,
					ParentID:      snap.parentID,
					Family:        snap.rec.Family,
					TargetCases:   snap.rec.TargetCases,
					LastOutcome:   lo,
					GuardrailLine: gl,
				})
				req.Messages = execSession.SnapshotForTurn(delta)
			}
			sum.Telemetry.LLMCalls++
			sum.Telemetry.ExecutorCalls++
			prop, perr := cfg.Proposer.Propose(ctx, req)
			recordPromptTokens(prop)
			if perr != nil {
				sum.Telemetry.FailedLLMCalls++
				recordFailureDigest("proposer error: " + perr.Error())
				continue
			}
			if execSession != nil {
				execSession.CommitTurn(delta, CompactAssistantJSON(prop))
			}
			if out := evalProposal(snap, 0, prop, "", 0, ""); out.err != nil {
				return sum, out.err
			}
			sum.IterationsRun++
		}
	}

	// Post-loop optional autotune if user provided a global TuneSpace.
	sum.Best = arch.Best()
	confirmChampion(ctx, &cfg, arch, &sum, outDir, sharedCache, defaultDev)
	sum.Best = arch.Best()
	if cfg.TuneSpace != nil && sum.Best != nil && sum.Best.ID != "root" && sum.TuneReport == nil {
		if tr, terr := RunAutotune(TuneConfig{
			TemplatePath:    sum.Best.SourcePath,
			ControlPath:     cfg.ControlPath,
			Cases:           cfg.Cases,
			Space:           *cfg.TuneSpace,
			Adapter:         cfg.Adapter,
			T1Resident:      cfg.T1Resident,
			Verifier:        cfg.Verifier,
			MemoryStore:     cfg.MemoryStore,
			ArchSpec:        cfg.ArchSpec,
			MultiFidelity:   cfg.MultiFidelityTune,
			PromoteTopK:     cfg.PromoteTopK,
			CacheFile:       cacheFile,
			OutputDir:       filepath.Join(outDir, "autotune"),
			SharedCacheRoot: sharedCache,
			Policy:          cfg.LintPolicy,
			CaseWeights:     cfg.CaseWeights,
			Seed:            cfg.Seed,
			SkipT0:          cfg.SkipT0,
			TimingMode:      cfg.TimingMode,
			FlushBytes:      cfg.FlushBytes,
			PairedProcs:     cfg.PairedProcs,
			PairedSample:    cfg.PairedSamples,
			Monitor:         cfg.Monitor,
			DeviceIndices:   cfg.DeviceIndices,
		}); terr == nil {
			sum.TuneReport = &tr
		}
	}

	sum.Portfolio = arch.PortfolioSummary(baselineUs)
	sum.GridOccupied = arch.GridSize()
	sum.Candidates = arch.All
	sum.Pareto = ComputePareto(points)
	sum.Telemetry.PortfolioSpeedup = sum.Portfolio.PortfolioSpeedup
	sum.Telemetry.TotalInputTokens = totalPromptTok
	sum.Telemetry.TotalCachedTokens = totalCachedTok
	sum.Telemetry.UncachedInputTokens = maxInt(0, totalPromptTok-totalCachedTok)
	sum.Telemetry.TotalOutputTokens = totalOutputTok
	sum.Telemetry.TotalLLMMs = totalLLMMs
	sum.Telemetry.TotalEvalMs = totalEvalMs
	sum.Telemetry.WallSec = math.Round(time.Since(runStart).Seconds()*100) / 100
	validNonRoot := 0
	for _, c := range arch.All {
		if c != nil && c.ID != "root" && c.Valid {
			validNonRoot++
		}
	}
	if execSession != nil {
		sum.Telemetry.EpochCompactions = execSession.Compactions()
		if sessionPath != "" {
			_ = execSession.Save(sessionPath)
		}
	}
	if validNonRoot > 0 && (totalPromptTok+totalOutputTok) > 0 {
		sum.Telemetry.TokensPerValidCandidate = float64(totalPromptTok+totalOutputTok) / float64(validNonRoot)
		sum.Telemetry.UncachedTokensPerValid = float64(sum.Telemetry.UncachedInputTokens+totalOutputTok) / float64(validNonRoot)
	}
	if sum.Best != nil && sum.Best.SpeedupPct > 0 && (sum.Telemetry.UncachedInputTokens+totalOutputTok) > 0 {
		sum.Telemetry.TokensPerPctGain = float64(sum.Telemetry.UncachedInputTokens+totalOutputTok) / sum.Best.SpeedupPct
	}
	if sum.Telemetry.CandidatesEvaluated > 0 {
		sum.Telemetry.ZeroLLMEvalPct = 100.0 * float64(sum.Telemetry.ZeroLLMEvals) / float64(sum.Telemetry.CandidatesEvaluated)
	}
	if firstTryAttempts > 0 {
		sum.Telemetry.FirstTryValidPct = 100.0 * float64(firstTryValid) / float64(firstTryAttempts)
	}
	if sum.Telemetry.LLMCalls > 0 {
		sum.Telemetry.EvaluationsPerLLMCall = float64(sum.Telemetry.CandidatesEvaluated) / float64(sum.Telemetry.LLMCalls)
	}
	if tpsCnt > 0 {
		sum.Telemetry.MeanTokensPerSec = tpsSum / float64(tpsCnt)
	}
	if totalPromptTok > 0 {
		sum.Telemetry.PrefixCacheHitPct = 100.0 * float64(totalCachedTok) / float64(totalPromptTok)
	}
	if warmPromptTok > 0 {
		sum.Telemetry.WarmPrefixCacheHitPct = 100.0 * float64(warmCachedTok) / float64(warmPromptTok)
	}
	if execWarmPromptTok > 0 {
		sum.Telemetry.ExecutorWarmCacheHitPct = 100.0 * float64(execWarmCachedTok) / float64(execWarmPromptTok)
	}

	// Optional shape dispatch router synthesis + C/C++ header generation.
	if cfg.EnableAutoRouter && cfg.Verifier != nil && len(cfg.CaseFeatures) == len(cfg.Cases) && len(cfg.Cases) > 0 {
		if art, rerr := SynthesizeDispatchRouter(cfg.Verifier, arch, cfg.Cases, cfg.CaseFeatures, baselineUs, len(cfg.Cases)*2, "interpolate"); rerr == nil {
			hdrPath := filepath.Join(outDir, "dispatch_router.h")
			_ = os.WriteFile(hdrPath, []byte(art.HeaderCode), 0o644)
			if rb, jerr := json.MarshalIndent(art, "", "  "); jerr == nil {
				_ = os.WriteFile(filepath.Join(outDir, "dispatch_router.json"), append(rb, '\n'), 0o644)
			}
			sum.Dispatch = &art
			sum.Telemetry.RouterSynthesized = true
			sum.Telemetry.RouterHeaderPath = hdrPath
		}
	}

	if b, err := json.MarshalIndent(sum, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(outDir, "optimize-summary.json"), append(b, '\n'), 0o644)
	}
	return sum, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// canSharePrefixSession returns true ONLY when Planner and Executor hit the same model,
// endpoint, and thinking configuration (our empirical probe showed toggling thinking
// on the same session busts the KV cache to 0%).
func canSharePrefixSession(planner Planner, executor Proposer) bool {
	if planner == nil || executor == nil {
		return false
	}
	pp, okP := planner.(*OpenAICompatProposer)
	ep, okE := executor.(*OpenAICompatProposer)
	if !okP || !okE {
		return false
	}
	return strings.TrimRight(pp.BaseURL, "/") == strings.TrimRight(ep.BaseURL, "/") &&
		pp.Model == ep.Model &&
		strings.ToLower(strings.TrimSpace(pp.ThinkingDialect)) == strings.ToLower(strings.TrimSpace(ep.ThinkingDialect)) &&
		strings.ToLower(strings.TrimSpace(pp.ReasoningEffort)) == strings.ToLower(strings.TrimSpace(ep.ReasoningEffort)) &&
		pp.DisableThinking == ep.DisableThinking &&
		pp.DisableThinkingOnRepair == ep.DisableThinkingOnRepair
}

func pairKey(a, b string) string {
	if a < b {
		return a + "|" + b
	}
	return b + "|" + a
}

func parseLineFromErr(msg string) []int {
	var ln int
	if idx := strings.Index(msg, "line "); idx >= 0 {
		if _, err := fmt.Sscanf(msg[idx+5:], "%d", &ln); err == nil && ln > 0 {
			return []int{ln}
		}
	}
	return nil
}

func isStageableVerdict(verdict string) bool {
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
	case "INCORRECT", "INCORRECT_ORACLE", "CHECK_MEASUREMENT", "COMPILE_ERROR", "REJECTED_T0", "UNCHANGED_BINARY", "SANITIZER_ERROR", "SUSPICIOUS_TOO_FAST":
		return false
	default:
		return true
	}
}

func checkStagingResourceExpect(rd *verify.ResourceDiffReport, expect string) (ok bool, improved bool) {
	exp := strings.ToLower(strings.TrimSpace(expect))
	if rd == nil {
		return true, false
	}
	ldsDown := rd.DeltaSmemBytes < 0
	spillDown := rd.DeltaSpillBytes < 0
	regsDown := rd.DeltaRegs != nil && *rd.DeltaRegs < 0
	anyDown := ldsDown || spillDown || regsDown
	switch exp {
	case "":
		return true, anyDown
	case "lds_down":
		return ldsDown, ldsDown
	case "spill_down":
		return spillDown, spillDown
	case "regs_down":
		return regsDown, regsDown
	case "any_down":
		return anyDown, anyDown
	default:
		return true, anyDown
	}
}
