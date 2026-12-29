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

	holdLessons bool // a campaign: learn collects in lessons, and the search state stays pending
	lessons     []func(context.Context)

	probeReg     *probe.Registry
	preflightIDs []string
	sched        *scheduler.Scheduler
	ledgerDB     *store.DB
	campaignID   string
	activeSubID  string
	gpuJobSeq    int64
	evolvedRules []harness.VerifierRule

	headroomUs      map[int]float64
	headroomLines   []string
	hardwareSummary string

	episodesSinceDream int

	mu         sync.Mutex
	sum        OptimizeSummary
	arch       *Archive
	bandit     *Bandit
	lh         *longHorizonEngine
	baselineUs map[int]float64

	failureDigests        []string
	episodePrefix         string // prefix of the memory episode IDs of this run
	lastCandidateEvidence string
	lastProfile           string // profile of the last judged candidate, when one was taken
	finalAblation         *FinalAblation
	routeBaselineUs       map[measureRoute]map[int]float64            // root baselines, per timing route
	routeSourceUs         map[measureRoute]map[string]map[int]float64 // cached timings by canonical source hash
	lastOutcomeLine       string
	lastGuardrailLine     string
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

// isOOMInfraError reports whether an adapter.ErrInfra error comes from a device OOM
// (such as reference_oom on a 24 GB GPU), where at most one short retry after cache
// eviction is useful and multi-minute backoff loops only stall the campaign worker.
func isOOMInfraError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "reference_oom") ||
		strings.Contains(msg, "out of memory") ||
		strings.Contains(msg, "outofmemoryerror")
}

// retryInfra calls fn again while it fails with adapter.ErrInfra, up to one attempt per delay.
// Setup faults are returned at once; OOM infra faults retry at most once (first delay) so
// deterministic VRAM ceilings fail fast instead of looping for 8+ minutes of backoff.
func retryInfra(ctx context.Context, fn func() error) error {
	err := fn()
	for attempt, delay := range infraRetryDelays {
		if ctx.Err() != nil || !errors.Is(err, adapter.ErrInfra) || errors.Is(err, adapter.ErrSetup) {
			return err
		}
		if attempt >= 1 && isOOMInfraError(err) {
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

// recordFile collects the raw samples of every screen of this run, for `kernel-agent-rsi replay`.
func (r *optimizeRun) recordFile() string { return filepath.Join(r.outDir, "recording.jsonl") }

func (r *optimizeRun) resultCacheFile() string {
	if !r.cfg.ReuseResults {
		return ""
	}
	return filepath.Join(r.outDir, "t2-results.json")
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
		SubmissionID:            id,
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
		CaseSpecs:               r.cfg.CaseSpecs,
		Seed:                    r.cfg.Seed,
		OracleConfig:            r.cfg.OracleConfig,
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

// saveSearchStateLocked checkpoints the archive and bandit when a state file is configured. In a campaign the
// checkpoint stays pending until the ledger has decided.
func (r *optimizeRun) saveSearchStateLocked() error {
	switch {
	case r.archPath == "":
		return nil
	case r.holdLessons:
		return r.writePendingState()
	}
	return errors.Join(r.bandit.Save(r.banditPath), r.arch.Save(r.archPath))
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
