package search

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TuneSpace defines discrete hyperparameter combinations for template placeholders (`{{KEY}}`),
// `#define KEY`, `constexpr ... KEY = ...;`, or `/* KARSI_PARAM:KEY */`.
type TuneSpace struct {
	Params       map[string][]string `json:"params"`
	Strategy     string              `json:"strategy"` // one of tuneStrategies; "" is grid
	MaxTrials    int                 `json:"max_trials,omitempty"`
	Seed         int64               `json:"seed,omitempty"`
	ThreadsParam string              `json:"threads_param,omitempty"`
	RegsParam    string              `json:"regs_param,omitempty"`
	SmemParam    string              `json:"smem_param,omitempty"`
}

// TuneTrial records one screened parameter assignment.
type TuneTrial struct {
	Params          map[string]string      `json:"params"`
	Stage           string                 `json:"stage"`
	Passed          bool                   `json:"passed"`
	Pruned          bool                   `json:"pruned,omitempty"`
	PruneWhy        string                 `json:"prune_reason,omitempty"`
	SpeedupPct      float64                `json:"speedup_pct"`
	Verdict         string                 `json:"verdict"`
	CandPath        string                 `json:"cand_path,omitempty"`
	EpisodeID       string                 `json:"episode_id,omitempty"`
	EpisodeError    string                 `json:"episode_error,omitempty"`
	Verdicts        []verify.VerdictResult `json:"verdicts,omitempty"`
	CaseLatenciesUs map[int]float64        `json:"case_latencies_us,omitempty"`
	CaseVerdicts    map[int]string         `json:"case_verdicts,omitempty"`
	CaseBaselineUs  map[int]float64        `json:"case_baseline_us,omitempty"`
	Aggregate       *funnel.Aggregate      `json:"aggregate,omitempty"`
}

// TuneReport summarizes an autotune sweep (including static feasibility pruning & multi-fidelity promotion).
type TuneReport struct {
	Strategy            string                 `json:"strategy"`
	TotalSpace          int                    `json:"total_space"`
	PrunedStatic        int                    `json:"pruned_static"`
	TrialsRun           int                    `json:"trials_run"`
	T1Screened          int                    `json:"t1_screened"`
	T2Verified          int                    `json:"t2_verified"`
	BestParams          map[string]string      `json:"best_params,omitempty"`
	BestGain            float64                `json:"best_gain_pct"`
	BestCandPath        string                 `json:"best_cand_path,omitempty"`
	BestEpisodeID       string                 `json:"best_episode_id,omitempty"`
	BestVerdicts        []verify.VerdictResult `json:"best_verdicts,omitempty"`
	BestCaseLatenciesUs map[int]float64        `json:"best_case_latencies_us,omitempty"`
	BestCaseVerdicts    map[int]string         `json:"best_case_verdicts,omitempty"`
	BestCaseBaselineUs  map[int]float64        `json:"best_case_baseline_us,omitempty"`
	BestAggregate       *funnel.Aggregate      `json:"best_aggregate,omitempty"`
	Precompiled         int                    `json:"precompiled,omitempty"` // trials compiled in parallel before timing
	PrecompileMs        int64                  `json:"precompile_ms,omitempty"`
	Reused              int                    `json:"reused,omitempty"` // T2 results taken from an identical binary
	Warnings            []string               `json:"warnings,omitempty"`
	Trials              []TuneTrial            `json:"trials"`
}

type TuneConfig struct {
	Ctx             context.Context // nil means context.Background()
	TemplatePath    string
	ControlPath     string
	Cases           []int
	Space           TuneSpace
	Adapter         *adapter.Runner
	Verifier        *verify.Client
	MemoryStore     *memory.Store
	Store           *store.DB
	CampaignID      string
	StudyID         string
	PreflightIDs    []string
	ArchSpec        *verify.ArchSpec
	CaseSpecs       map[int]verify.CasePhysicsSpec
	EvolvedRules    []harness.VerifierRule
	ObjectiveMode   string
	MultiFidelity   bool
	PromoteTopK     int
	OutputDir       string
	SkipT0          bool
	TimingMode      string
	FlushBytes      int64
	PairedProcs     int
	PairedSample    int
	Monitor         string
	DeviceIndices   []int
	Policy          *verify.PreflightPolicy
	CaseWeights     map[int]float64
	Seed            int
	SharedCacheRoot string
	// Scheduler, together with SharedCacheRoot, compiles trials in parallel before they are timed.
	Scheduler         *scheduler.Scheduler
	RecordFile        string
	PromotionRule     string
	GuardrailPct      float64
	GuardrailMaxPairs int
}

// tuneStrategies are the strategies that RunAutotune has a sweep for.
var tuneStrategies = []string{"grid", "random", "coordinate", "surrogate", "eagle"}

// RunAutotune decouples discrete parameter sweeps from LLM structural edits,
// optionally pruning infeasible hardware configs statically and screening with
// multi-fidelity T1 -> Top-K fresh isolated T2 promotion.
func RunAutotune(cfg TuneConfig) (TuneReport, error) {
	t, err := newTuner(cfg)
	if err != nil {
		return TuneReport{}, err
	}
	switch t.rep.Strategy {
	case "eagle":
		err = t.sweepEagle()
	case "coordinate":
		err = t.sweepCoordinate()
	case "surrogate":
		err = t.sweepSurrogate()
	case "random":
		err = t.sweepList(expandRandom(cfg.Space))
	default:
		err = t.sweepList(expandGrid(cfg.Space))
	}
	if err == nil && cfg.MultiFidelity {
		err = t.promoteWinners()
	}
	return t.rep, err
}

var autotuneRunSeq atomic.Int64

// tuner is the state of one RunAutotune call.
type tuner struct {
	cfg        TuneConfig
	tmpl       string
	ext        string
	outDir     string
	cacheFile  string
	defaultDev int
	studyRunID string
	sched      *scheduler.Scheduler
	preflight  []string

	mu       sync.Mutex // guards the counters in rep while several GPUs screen in parallel
	rep      TuneReport
	bestGain float64
}

func newTuner(cfg TuneConfig) (*tuner, error) {
	if cfg.Ctx == nil {
		cfg.Ctx = context.Background()
	}
	raw, err := os.ReadFile(cfg.TemplatePath)
	if err != nil {
		return nil, err
	}
	if ctrl, err := os.ReadFile(cfg.ControlPath); err == nil {
		// The precompile filter and the screen must agree on what T0 rejects.
		cfg.Policy = harness.PolicyWithControlContext(cfg.Policy, cfg.ControlPath, ctrl)
	}
	strat := cmp.Or(strings.ToLower(strings.TrimSpace(cfg.Space.Strategy)), "grid")
	if !slices.Contains(tuneStrategies, strat) {
		return nil, fmt.Errorf("unknown strategy %q (want one of %s)", cfg.Space.Strategy, strings.Join(tuneStrategies, ", "))
	}
	dev := 0
	if len(cfg.DeviceIndices) > 0 {
		dev = cfg.DeviceIndices[0]
	}
	studyBase := strings.TrimSpace(cfg.StudyID)
	if studyBase == "" {
		studyBase = fmt.Sprintf("autotune-%d-%d", time.Now().UTC().UnixNano(), autotuneRunSeq.Add(1))
	}
	effSched := cfg.Scheduler
	preflight := slices.Clone(cfg.PreflightIDs)
	if effSched == nil && cfg.Store != nil {
		effSched, preflight = scheduler.NewCampaignJobScheduler(cfg.Store, scheduler.CampaignProbeOptions{
			CampaignID:  cfg.CampaignID,
			DeviceIndex: dev,
			Monitor:     cfg.Monitor,
			ControlPath: cfg.ControlPath,
		})
	}
	t := &tuner{
		cfg:        cfg,
		tmpl:       string(raw),
		ext:        filepath.Ext(cfg.TemplatePath),
		outDir:     cfg.OutputDir,
		defaultDev: dev,
		studyRunID: studyBase,
		sched:      effSched,
		preflight:  preflight,
		rep:        TuneReport{Strategy: strat, TotalSpace: totalSpaceSize(cfg.Space)},
		bestGain:   math.Inf(-1),
	}
	if t.outDir == "" {
		t.outDir, err = os.MkdirTemp("", "karsi-tune-*")
		if err != nil {
			return nil, err
		}
	}
	_ = os.MkdirAll(t.outDir, 0o755)
	t.cacheFile = filepath.Join(t.outDir, "t1-cache.json")
	if t.ext == "" {
		t.ext = ".txt"
	}
	return t, nil
}

func prunedTrial(params map[string]string, why string) TuneTrial {
	return TuneTrial{
		Params:   params,
		Stage:    "STATIC_PRUNE",
		Passed:   false,
		Pruned:   true,
		PruneWhy: why,
		Verdict:  "PRUNED_STATIC",
	}
}

// eval renders and screens one parameter assignment. It is safe to call from several goroutines.
func (t *tuner) eval(idx int, params map[string]string, t1Only bool, devIdx int) (TuneTrial, error) {
	if err := t.cfg.Ctx.Err(); err != nil {
		return TuneTrial{}, err
	}
	if ok, why := checkStaticFeasibility(params, t.cfg.Space, t.cfg.ArchSpec); !ok {
		t.mu.Lock()
		t.rep.PrunedStatic++
		t.mu.Unlock()
		return prunedTrial(params, why), nil
	}
	rendered, err := renderTemplate(t.tmpl, params)
	if err != nil {
		return TuneTrial{}, err
	}
	candPath := t.trialPath(idx)
	if err := os.WriteFile(candPath, []byte(rendered), 0o644); err != nil {
		return TuneTrial{}, err
	}
	var srep funnel.ScreenReport
	sc := t.screenConfig(idx, candPath, t1Only, devIdx)
	sc.EpisodeID = fmt.Sprintf("%s-tune-%03d", t.studyRunID, idx)
	err = retryInfra(t.cfg.Ctx, func() (err error) {
		sc.Ctx = t.cfg.Ctx
		srep, err = funnel.RunScreenWithScheduler(sc, t.sched, t.preflight...)
		return err
	})
	if err != nil {
		return TuneTrial{}, err
	}
	trial := TuneTrial{Params: params, Stage: srep.StageReached, Passed: srep.Passed, CandPath: candPath}
	if t1Only {
		t.mu.Lock()
		t.rep.T1Screened++
		t.mu.Unlock()
		trial.SpeedupPct = funnel.WeightedT1GainPctWithMode(srep.T1Summary, t.cfg.CaseWeights, t.cfg.ObjectiveMode)
		trial.Verdict = "T1_SCREENED"
		if !srep.Passed {
			trial.Verdict = "REJECTED_" + srep.StageReached
		}
		return trial, nil
	}
	t.mu.Lock()
	t.rep.T2Verified++
	if srep.ReusedFrom != "" {
		t.rep.Reused++
	}
	t.mu.Unlock()
	trial.SpeedupPct, trial.Verdict = screenVerdictGain(srep, t.cfg.CaseWeights, t.cfg.ObjectiveMode)
	trial.Aggregate = srep.Aggregate
	if len(srep.Verdicts) == 0 {
		trial.Verdict = "REJECTED_" + srep.StageReached
	}
	trial.EpisodeID = srep.EpisodeRecorded
	if srep.EpisodeError != "" {
		trial.EpisodeError = srep.EpisodeError
		t.mu.Lock()
		t.rep.Warnings = append(t.rep.Warnings, fmt.Sprintf("trial %03d memory write failed: %s", idx, srep.EpisodeError))
		t.mu.Unlock()
	}
	trial.Verdicts = srep.Verdicts
	trial.CaseLatenciesUs, trial.CaseVerdicts, trial.CaseBaselineUs = extractCaseMetrics(srep.Verdicts)
	return trial, nil
}

func (t *tuner) screenConfig(idx int, candPath string, t1Only bool, devIdx int) funnel.ScreenConfig {
	lam := 0.5
	sc := OptimizeConfig{
		ControlPath:       t.cfg.ControlPath,
		Cases:             t.cfg.Cases,
		Adapter:           t.cfg.Adapter,
		Verifier:          t.cfg.Verifier,
		MemoryStore:       t.cfg.MemoryStore,
		ArchSpec:          t.cfg.ArchSpec,
		CaseSpecs:         t.cfg.CaseSpecs,
		ObjectiveMode:     t.cfg.ObjectiveMode,
		LintPolicy:        t.cfg.Policy,
		CaseWeights:       t.cfg.CaseWeights,
		Seed:              t.cfg.Seed,
		SkipT0:            t.cfg.SkipT0,
		TimingMode:        t.cfg.TimingMode,
		FlushBytes:        t.cfg.FlushBytes,
		PairedProcs:       t.cfg.PairedProcs,
		PairedSamples:     t.cfg.PairedSample,
		Monitor:           t.cfg.Monitor,
		PromotionRule:     t.cfg.PromotionRule,
		GuardrailPct:      t.cfg.GuardrailPct,
		GuardrailMaxPairs: t.cfg.GuardrailMaxPairs,
	}.BuildScreenConfig(t.cfg.Ctx, candPath)
	sc.CampaignID = t.cfg.CampaignID
	sc.Confirmed = false
	sc.EvolvedRules = t.cfg.EvolvedRules
	sc.Family = memory.FamilySweep
	sc.CacheFile = t.cacheFile
	sc.OutputDir = filepath.Join(t.outDir, fmt.Sprintf("out_%03d", idx))
	sc.SharedCacheRoot = t.cfg.SharedCacheRoot
	sc.T1Only = t1Only
	sc.DeviceIndex = devIdx
	sc.EarlyStopLambda = &lam
	sc.RecordFile = t.cfg.RecordFile
	if t1Only {
		sc.MemoryStore = nil
	}
	return sc
}

// record adds a finished trial to the report. It reports whether the trial is the best so far.
func (t *tuner) record(tr TuneTrial) bool {
	if !tr.Pruned {
		t.rep.TrialsRun++
	}
	t.rep.Trials = append(t.rep.Trials, tr)
	if best := tr.Passed && tr.SpeedupPct > t.bestGain; !best {
		return false
	}
	t.bestGain = tr.SpeedupPct
	// A T1 gain only ranks trials; the reported winner must come from T2.
	if !t.cfg.MultiFidelity {
		t.setBest(tr)
	}
	return true
}

func (t *tuner) setBest(tr TuneTrial) {
	t.rep.BestGain = tr.SpeedupPct
	t.rep.BestParams = tr.Params
	t.rep.BestCandPath = tr.CandPath
	t.rep.BestEpisodeID = tr.EpisodeID
	t.rep.BestVerdicts = tr.Verdicts
	t.rep.BestCaseLatenciesUs = tr.CaseLatenciesUs
	t.rep.BestCaseVerdicts = tr.CaseVerdicts
	t.rep.BestCaseBaselineUs = tr.CaseBaselineUs
	t.rep.BestAggregate = tr.Aggregate
}

// promoteWinners verifies the top T1 trials at T2.
func (t *tuner) promoteWinners() error {
	promoteK := t.cfg.PromoteTopK
	if promoteK <= 0 {
		promoteK = 2
	}
	var cands []TuneTrial
	seen := make(map[string]bool)
	for _, tr := range t.rep.Trials {
		if tr.Pruned || !tr.Passed {
			continue
		}
		k := paramsKey(tr.Params)
		if seen[k] {
			continue
		}
		seen[k] = true
		cands = append(cands, tr)
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].SpeedupPct > cands[j].SpeedupPct })
	if len(cands) > promoteK {
		cands = cands[:promoteK]
	}
	bestGain := math.Inf(-1)
	nextIdx := len(t.rep.Trials) + 1
	for i, c := range cands {
		verified, err := t.eval(nextIdx+i, c.Params, false, t.defaultDev)
		if err != nil {
			return err
		}
		t.rep.Trials = append(t.rep.Trials, verified)
		if verified.Passed && verified.SpeedupPct > bestGain {
			bestGain = verified.SpeedupPct
			t.setBest(verified)
		}
	}
	return nil
}

// screenVerdictGain is weightedVerdictGainMode for a finished screen. The guardrail rule accepts a
// candidate on its objective, so an undecided case does not name the result.
func screenVerdictGain(rep funnel.ScreenReport, weights map[int]float64, mode string) (float64, string) {
	gain, verdict := weightedVerdictGainMode(rep.Verdicts, weights, mode)
	if rep.Passed && rep.Aggregate != nil && rep.Aggregate.Guardrail != nil {
		verdict = "GAIN"
	}
	return gain, verdict
}

// weightedVerdictGainMode returns the weighted objective reduction (total_time or geomean)
// across cases and the worst verdict by severity.
func weightedVerdictGainMode(verdicts []verify.VerdictResult, weights map[int]float64, mode string) (float64, string) {
	if len(verdicts) == 0 {
		return 0, "UNKNOWN"
	}
	agg := funnel.AggregateVerdictsWithMode(verdicts, weights, mode)
	return agg.GainPct, agg.WorstVerdict
}
