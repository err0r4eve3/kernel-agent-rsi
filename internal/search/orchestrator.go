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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// optimizeRun holds the deterministic evaluation and archive state of one campaign evaluation run.
type optimizeRun struct {
	cfg      OptimizeConfig
	runStart time.Time

	outDir      string
	sharedCache string
	cacheFile   string
	ext         string
	archPath    string
	banditPath  string
	ctrlRaw     []byte
	defaultDev  int

	holdLessons bool // learn collects in lessons instead of running at once
	lessons     []func(context.Context)

	idPrefix string // "" in the first run, "s<n>-" when run n resumes a state file

	probeReg     *probe.Registry
	preflightIDs []string
	sched        *scheduler.Scheduler
	campaignID   string
	activeSubID  string
	gpuJobSeq    int64
	evolvedRules []harness.VerifierRule

	headroomUs      map[int]float64
	headroomLines   []string
	hardwareSummary string

	episodesSinceDream int
	totalEvalMs        int64
	points             []CostPoint
	seenSweeps         map[string]bool

	mu             sync.Mutex
	sum            OptimizeSummary
	arch           *Archive
	bandit         *Bandit
	lh             *longHorizonEngine
	baselineUs     map[int]float64
	seenCanonical  map[string]bool
	noveltyGate    evo.NoveltyGate
	noveltyArchive []string

	firstTryAttempts int
	firstTryValid    int

	failureDigests           []string
	episodePrefix            string // prefix of the memory episode IDs of this run
	lastCandidateEvidence    string
	lastProfile              string // profile of the last judged candidate, when one was taken
	finalAblation            *FinalAblation
	routeBaselineUs          map[measureRoute]map[int]float64            // root baselines, per timing route
	routeSourceUs            map[measureRoute]map[string]map[int]float64 // cached timings by canonical source hash
	lastResourceDiffSummary  string
	lastNumericalDiagSummary string
	lastOutcomeLine          string
	lastGuardrailLine        string
}

var errWallBudgetReached = errors.New("wall_budget_reached")

func (r *optimizeRun) repairWallBudgetReached() bool {
	if r.cfg.WallBudgetSec <= 0 {
		return false
	}
	return time.Since(r.runStart) >= time.Duration(r.cfg.WallBudgetSec)*time.Second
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

// screen runs the funnel through the unified scheduler (when configured) and tries again when the infrastructure failed.
func (r *optimizeRun) screen(ctx context.Context, cfg funnel.ScreenConfig) (funnel.ScreenReport, error) {
	cfg.Ctx = ctx
	var rep funnel.ScreenReport
	err := retryInfra(ctx, func() (err error) {
		if r.sched == nil {
			rep, err = funnel.RunScreen(cfg)
			return err
		}
		_, err = r.sched.Submit(ctx, scheduler.WorkItem{
			ID:         cfg.EpisodeID,
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceGPU,
			Slot:       fmt.Sprintf("slot-%d", cfg.DeviceIndex),
			Preflight:  r.preflightIDs,
			Execute: func(sctx context.Context) error {
				cfg.Ctx = sctx
				var ferr error
				rep, ferr = funnel.RunScreen(cfg)
				return ferr
			},
		})
		if err != nil && strings.Contains(err.Error(), "preflight probe") {
			err = hostGuardFault(err)
		}
		return err
	})
	if r.probeReg != nil && r.cfg.Store != nil {
		if perr := r.probeReg.LastPersistError(); perr != nil {
			_, _, _ = r.cfg.Store.RecordFriction(context.WithoutCancel(ctx), store.Friction{
				CampaignID: r.campaignID,
				Source:     store.FrictionEngine,
				Kind:       "infra-error",
				PatternKey: "probe.persist_error",
				Signature:  "probe:persist_error:" + r.campaignID,
				Tool:       "probe",
				Text:       "probe event persistence error: " + perr.Error(),
				Evidence:   r.activeSubID,
			})
		}
	}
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
