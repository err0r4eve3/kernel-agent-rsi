package search

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

// optimizeRun is the state of one RunOptimize call. The LLM producer goroutine of the overlapping
// modes and the evaluator share it: fields below mu are guarded by mu wherever both can run.
type optimizeRun struct {
	cfg      OptimizeConfig
	runStart time.Time

	outDir      string
	sharedCache string
	cacheFile   string
	ext         string
	archPath    string
	banditPath  string
	sessionPath string
	ctrlRaw     []byte
	defaultDev  int

	holdLessons bool // learn collects in lessons instead of running at once
	lessons     []func(context.Context)

	idPrefix string // "" in the first run, "s<n>-" when run n resumes a state file

	probeReg     *probe.Registry
	preflightIDs []string
	sched        *scheduler.Scheduler
	campaignID   string
	evolvedRules []harness.VerifierRule

	headroomUs      map[int]float64
	headroomLines   []string
	hardwareSummary string
	staticPrefix    string
	orchMode        string
	execSession     *PrefixSession
	planSession     *PrefixSession

	// Touched only by the goroutine that evaluates candidates.
	triedCrossovers    map[string]bool
	episodesSinceDream int
	totalEvalMs        int64
	points             []CostPoint
	seenSweeps         map[string]bool
	llmFailures        int // consecutive failed executor LLM calls

	mu             sync.Mutex
	sum            OptimizeSummary
	arch           *Archive
	bandit         *Bandit
	lh             *longHorizonEngine
	baselineUs     map[int]float64
	seenCanonical  map[string]bool
	noveltyGate    evo.NoveltyGate
	noveltyArchive []string
	usage          llmUsage

	firstTryAttempts int
	firstTryValid    int

	feedback                 feedbackLog
	failureDigests           []string
	lastPortfolioLine        string
	episodePrefix            string // prefix of the memory episode IDs of this run
	lastCandidateEvidence    string
	lastProfile              string // profile of the last judged candidate, when one was taken
	finalAblation            *FinalAblation
	routeBaselineUs          map[measureRoute]map[int]float64            // tool-loop root baselines, per timing route
	routeSourceUs            map[measureRoute]map[string]map[int]float64 // tool-loop cached timings by canonical source hash
	lastResourceDiffSummary  string
	lastNumericalDiagSummary string
	lastOutcomeLine          string
	lastGuardrailLine        string
}

// RunOptimize executes the autonomous search loop (kopt) strictly decoupled from the judge (funnel).
// When PrefetchDepth >= 1, LLM generation overlaps with single-GPU evaluation in a safe producer-consumer pipeline.
func RunOptimize(ctx context.Context, cfg OptimizeConfig) (OptimizeSummary, error) {
	isAgentOrTool := cfg.UseToolMicroLoop || strings.EqualFold(strings.TrimSpace(cfg.OrchestratorMode), "agent")
	if cfg.Proposer == nil && !(isAgentOrTool && cfg.OrchestrateClient != nil) {
		return OptimizeSummary{}, fmt.Errorf("OptimizeConfig.Proposer is required")
	}
	r, err := newOptimizeRun(ctx, cfg)
	if err != nil {
		return OptimizeSummary{}, err
	}
	err = r.runDay0Tune(ctx)
	if err == nil {
		err = r.runLoop(ctx)
	}
	// A stopped run still reports what it measured and stays resumable.
	err = r.finish(ctx, err)
	return r.sum, err
}

func (r *optimizeRun) runLoop(ctx context.Context) error {
	switch {
	case r.orchMode == "agent":
		return r.runAgentMode(ctx)
	case r.orchMode == "plan-execute" && r.cfg.Planner != nil:
		return newPlanExecutor(r).run(ctx)
	case r.orchMode == "pipelined" && r.cfg.Budget > 1:
		return r.runPipelined(ctx)
	default:
		return r.runSequential(ctx)
	}
}

// maxConsecutiveLLMFailures stops a run whose LLM endpoint is down or rejects the key.
const maxConsecutiveLLMFailures = 5

// noteLLMResult tracks consecutive failures of the LLM that writes candidates. A non-nil result means
// the run must stop: it was canceled, or that LLM is unusable. A reply that arrived but could not be
// parsed is neither a failure of the endpoint nor proof of progress, so it leaves the count unchanged.
// Planner failures do not count, because direct executor steps replace the plan.
func (r *optimizeRun) noteLLMResult(ctx context.Context, err error) error {
	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}
	if err == nil {
		r.llmFailures = 0
		return nil
	}
	if errors.Is(err, ErrUnusableReply) {
		return nil
	}
	r.llmFailures++
	if n := r.llmFailures; n >= maxConsecutiveLLMFailures {
		return fmt.Errorf("stopped after %d consecutive LLM failures: %w", n, err)
	}
	return nil
}

// errWallBudgetReached stops starting new search iterations early enough for confirmChampion to finish.
var errWallBudgetReached = errors.New("wall_budget_reached")

// confirmReserveSec reserves wall-clock time at the end of a budgeted run for confirmChampion.
func (r *optimizeRun) confirmReserveSec() int {
	if !r.confirmsChampion() || r.cfg.WallBudgetSec <= 0 {
		return 0
	}
	if r.cfg.WallBudgetSec < 30 {
		return r.cfg.WallBudgetSec / 3
	}
	res := r.cfg.WallBudgetSec / 4
	if res < 15 {
		res = 15
	}
	if res > 120 {
		res = 120
	}
	return res
}

func (r *optimizeRun) wallBudgetReached() bool {
	if r.cfg.WallBudgetSec <= 0 {
		return false
	}
	cutoff := maxInt(1, r.cfg.WallBudgetSec-r.confirmReserveSec())
	return time.Since(r.runStart) >= time.Duration(cutoff)*time.Second
}

func (r *optimizeRun) repairWallBudgetReached() bool {
	if r.cfg.WallBudgetSec <= 0 {
		return false
	}
	cutoff := maxInt(1, r.cfg.WallBudgetSec-r.confirmReserveSec()/2)
	return time.Since(r.runStart) >= time.Duration(cutoff)*time.Second
}

// stopsRun reports whether an evaluation error says nothing about the candidate: the run was canceled,
// or the evaluation infrastructure itself is broken.
func stopsRun(ctx context.Context, err error) bool {
	return err != nil && (ctx.Err() != nil || errors.Is(err, adapter.ErrInfra))
}

// infraRetryDelays are the waits before each new attempt after an infrastructure failure. Together they
// outlast a neighbor that occupies the host or the GPU for some minutes.
var infraRetryDelays = []time.Duration{5 * time.Second, 30 * time.Second, 2 * time.Minute, 5 * time.Minute}

// retryInfra calls fn again while it fails with adapter.ErrInfra, up to one attempt per delay.
// Setup faults are returned at once, because waiting does not fix them.
func retryInfra(ctx context.Context, fn func() error) error {
	err := fn()
	for _, delay := range infraRetryDelays {
		if ctx.Err() != nil || !errors.Is(err, adapter.ErrInfra) || errors.Is(err, adapter.ErrSetup) {
			return err
		}
		fmt.Fprintf(os.Stderr, "evaluation infrastructure failed, next attempt in %s: %v\n", delay, err)
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(delay):
		}
		err = fn()
	}
	return err
}

// hostGuardFault marks a failed preflight probe as an infrastructure failure: the host is busy, and the
// candidate has not run yet.
func hostGuardFault(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%w: host guard blocked GPU eval: %w", adapter.ErrInfra, err)
}

// screen runs the funnel and tries again when the infrastructure failed.
func (r *optimizeRun) screen(ctx context.Context, cfg funnel.ScreenConfig) (funnel.ScreenReport, error) {
	cfg.Ctx = ctx
	var rep funnel.ScreenReport
	err := retryInfra(ctx, func() (err error) {
		rep, err = funnel.RunScreen(cfg)
		return err
	})
	return rep, err
}

// tuneConfig is the shared autotune setup; it verifies the top trials at T2.
func (r *optimizeRun) tuneConfig(ctx context.Context, templatePath string, space TuneSpace, outName string) TuneConfig {
	tc := TuneConfig{
		Ctx:             ctx,
		TemplatePath:    templatePath,
		ControlPath:     r.cfg.ControlPath,
		Cases:           r.cfg.Cases,
		Space:           space,
		Adapter:         r.cfg.Adapter,
		T1Resident:      r.cfg.T1Resident,
		Verifier:        r.cfg.Verifier,
		MemoryStore:     r.cfg.MemoryStore,
		Store:           r.cfg.Store,
		StudyID:         r.campaignID + "-" + outName,
		ArchSpec:        r.cfg.ArchSpec,
		EvolvedRules:    r.evolvedRules,
		ObjectiveMode:   r.cfg.ObjectiveMode,
		MultiFidelity:   true,
		PromoteTopK:     maxInt(1, r.cfg.PromoteTopK),
		CacheFile:       r.cacheFile,
		OutputDir:       unusedPath(filepath.Join(r.outDir, outName), ""),
		SharedCacheRoot: r.sharedCache,
		Policy:          r.cfg.LintPolicy,
		CaseWeights:     r.cfg.CaseWeights,
		Seed:            r.cfg.Seed,
		SkipT0:          r.cfg.SkipT0,
		TimingMode:      r.cfg.TimingMode,
		FlushBytes:      r.cfg.FlushBytes,
		PairedProcs:     r.cfg.PairedProcs,
		PairedSample:    r.cfg.PairedSamples,
		Monitor:         r.cfg.Monitor,
		DeviceIndices:   r.cfg.DeviceIndices,

		RecordFile:        r.recordFile(),
		ResultCacheFile:   r.resultCacheFile(),
		PromotionRule:     r.cfg.PromotionRule,
		GuardrailPct:      r.cfg.GuardrailPct,
		GuardrailMaxPairs: r.cfg.GuardrailMaxPairs,
	}
	if r.cfg.ParallelCompile {
		tc.Scheduler = r.sched
	}
	return tc
}

// recordFile collects the raw samples of every screen of this run, for `kernel-agent-rsi replay`.
func (r *optimizeRun) recordFile() string { return filepath.Join(r.outDir, "recording.jsonl") }

func (r *optimizeRun) resultCacheFile() string {
	if !r.cfg.ReuseResults {
		return ""
	}
	return filepath.Join(r.outDir, "t2-results.json")
}

func (r *optimizeRun) countSweep(tr TuneReport) {
	r.sum.Telemetry.PrecompiledTrials += tr.Precompiled
	r.sum.Telemetry.PrecompileMs += tr.PrecompileMs
	r.sum.Telemetry.ResultReuses += tr.Reused
}

// screenConfig is the shared funnel setup for one candidate file.
func (r *optimizeRun) screenConfig(id, path, family string) funnel.ScreenConfig {
	return funnel.ScreenConfig{
		ControlPath:             r.cfg.ControlPath,
		CandidatePath:           path,
		Cases:                   r.cfg.Cases,
		Adapter:                 r.cfg.Adapter,
		T1Resident:              r.cfg.T1Resident,
		ResidentT2:              r.cfg.SearchResidentT2,
		ObjectiveMode:           r.cfg.ObjectiveMode,
		Verifier:                r.cfg.Verifier,
		MemoryStore:             r.cfg.MemoryStore,
		ArchSpec:                r.cfg.ArchSpec,
		EvolvedRules:            r.evolvedRules,
		EpisodeID:               r.episodePrefix + id,
		Family:                  family,
		CacheFile:               r.cacheFile,
		OutputDir:               filepath.Join(r.outDir, "screen-"+id),
		SharedCacheRoot:         r.sharedCache,
		SkipT0:                  r.cfg.SkipT0,
		TimingMode:              r.cfg.TimingMode,
		FlushBytes:              r.cfg.FlushBytes,
		PairedProcs:             r.cfg.PairedProcs,
		PairedSamples:           r.cfg.PairedSamples,
		Monitor:                 r.cfg.Monitor,
		DeviceIndex:             r.defaultDev,
		CaseWeights:             r.cfg.CaseWeights,
		Seed:                    r.cfg.Seed,
		Policy:                  r.cfg.LintPolicy,
		T1PruneMaxRegressionPct: r.cfg.T1PruneMaxRegressionPct,
		T1PruneAuditRate:        r.cfg.T1PruneAuditRate,
		AdaptiveT2:              r.cfg.AdaptiveT2,
		RecordFile:              r.recordFile(),
		ResultCacheFile:         r.resultCacheFile(),
		PromotionRule:           r.cfg.PromotionRule,
		GuardrailPct:            r.cfg.GuardrailPct,
		GuardrailMaxPairs:       r.cfg.GuardrailMaxPairs,
	}
}

// saveSearchStateLocked checkpoints the archive and bandit when a state file is configured.
func (r *optimizeRun) saveSearchStateLocked() {
	if r.archPath != "" {
		_ = r.arch.Save(r.archPath)
		_ = r.bandit.Save(r.banditPath)
	}
}

// unusedPath returns base+ext, or base.2+ext, base.3+ext, ... when that name exists. Archived
// candidates point at their source files, so a later run must not write over them.
func unusedPath(base, ext string) string {
	path := base + ext
	for n := 2; ; n++ {
		if _, err := os.Lstat(path); err != nil {
			return path
		}
		path = fmt.Sprintf("%s.%d%s", base, n, ext)
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
