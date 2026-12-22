package search

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"time"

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
	switch {
	case r.orchMode == "plan-execute" && r.cfg.Planner != nil:
		err = newPlanExecutor(r).run(ctx)
	case r.orchMode == "pipelined" && r.cfg.Budget > 1:
		err = r.runPipelined(ctx)
	default:
		err = r.runSequential(ctx)
	}
	if err != nil {
		return r.sum, err
	}
	r.finish(ctx)
	return r.sum, nil
}

// tuneConfig is the shared autotune setup; it verifies the top trials at T2.
func (r *optimizeRun) tuneConfig(templatePath string, space TuneSpace, outName string) TuneConfig {
	return TuneConfig{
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
		OutputDir:       filepath.Join(r.outDir, outName),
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

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
