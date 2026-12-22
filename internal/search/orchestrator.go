package search

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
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
	idPrefix    string // "" in the first run, "s<n>-" when run n resumes a state file

	probeReg     *probe.Registry
	preflightIDs []string
	sched        *scheduler.Scheduler
	campaignID   string

	headroomUs    map[int]float64
	headroomLines []string
	staticPrefix  string
	orchMode      string
	execSession   *PrefixSession
	planSession   *PrefixSession

	// Touched only by the goroutine that evaluates candidates.
	triedCrossovers    map[string]bool
	episodesSinceDream int
	totalEvalMs        int64
	points             []CostPoint
	seenSweeps         map[string]bool
	llmFailures        map[string]int // consecutive failed LLM calls by role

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
	lastCandidateEvidence    string
	lastResourceDiffSummary  string
	lastNumericalDiagSummary string
	lastOutcomeLine          string
	lastGuardrailLine        string
}

// RunOptimize executes the autonomous search loop (kopt) strictly decoupled from the judge (funnel).
// When PrefetchDepth >= 1, LLM generation overlaps with single-GPU evaluation in a safe producer-consumer pipeline.
func RunOptimize(ctx context.Context, cfg OptimizeConfig) (OptimizeSummary, error) {
	if cfg.Proposer == nil {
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

const (
	rolePlanner  = "planner"
	roleExecutor = "executor"
)

// noteLLMResult tracks consecutive LLM failures. A non-nil result means the run must stop: it was
// canceled, or the LLM is unusable. A reply that arrived but could not be parsed is neither a
// failure of the endpoint nor proof of progress, so it leaves the count unchanged. The planner and the
// executor may use different endpoints, so each role has its own count.
func (r *optimizeRun) noteLLMResult(ctx context.Context, role string, err error) error {
	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}
	if err == nil {
		r.llmFailures[role] = 0
		return nil
	}
	if errors.Is(err, errUnusableReply) {
		return nil
	}
	r.llmFailures[role]++
	if n := r.llmFailures[role]; n >= maxConsecutiveLLMFailures {
		return fmt.Errorf("stopped after %d consecutive %s LLM failures: %w", n, role, err)
	}
	return nil
}

// stopsRun reports whether an evaluation error says nothing about the candidate: the run was canceled,
// or the evaluation infrastructure itself is broken.
func stopsRun(ctx context.Context, err error) bool {
	return err != nil && (ctx.Err() != nil || errors.Is(err, adapter.ErrInfra))
}

// screen runs the funnel and retries once when the infrastructure failed, because a neighbor on the
// same GPU can break one control run.
func (r *optimizeRun) screen(ctx context.Context, cfg funnel.ScreenConfig) (funnel.ScreenReport, error) {
	cfg.Ctx = ctx
	rep, err := funnel.RunScreen(cfg)
	if err != nil && ctx.Err() == nil && errors.Is(err, adapter.ErrInfra) {
		rep, err = funnel.RunScreen(cfg)
	}
	return rep, err
}

// tuneConfig is the shared autotune setup; it verifies the top trials at T2.
func (r *optimizeRun) tuneConfig(ctx context.Context, templatePath string, space TuneSpace, outName string) TuneConfig {
	return TuneConfig{
		Ctx:             ctx,
		TemplatePath:    templatePath,
		ControlPath:     r.cfg.ControlPath,
		Cases:           r.cfg.Cases,
		Space:           space,
		Adapter:         r.cfg.Adapter,
		T1Resident:      r.cfg.T1Resident,
		Verifier:        r.cfg.Verifier,
		MemoryStore:     r.cfg.MemoryStore,
		ArchSpec:        r.cfg.ArchSpec,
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
	}
}

// screenConfig is the shared funnel setup for one candidate file.
func (r *optimizeRun) screenConfig(id, path, family string) funnel.ScreenConfig {
	return funnel.ScreenConfig{
		ControlPath:             r.cfg.ControlPath,
		CandidatePath:           path,
		Cases:                   r.cfg.Cases,
		Adapter:                 r.cfg.Adapter,
		T1Resident:              r.cfg.T1Resident,
		Verifier:                r.cfg.Verifier,
		MemoryStore:             r.cfg.MemoryStore,
		ArchSpec:                r.cfg.ArchSpec,
		EpisodeID:               "opt-" + id,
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
