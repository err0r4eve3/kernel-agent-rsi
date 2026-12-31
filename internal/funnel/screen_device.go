package funnel

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

func (s *screenRun) runStages(stages []func() (bool, error)) (bool, error) {
	for _, stage := range stages {
		if cerr := s.cfg.Ctx.Err(); cerr != nil {
			return false, fmt.Errorf("screen canceled: %w", cerr)
		}
		done, serr := stage()
		if cerr := s.cfg.Ctx.Err(); serr != nil && cerr != nil && !errors.Is(serr, cerr) {
			serr = fmt.Errorf("screen canceled: %w (%v)", cerr, serr)
		}
		if done || serr != nil {
			return true, serr
		}
	}
	return false, nil
}

func isSyntheticAdapter(cfg ScreenConfig) bool {
	return cfg.T1Resident == nil && cfg.Adapter != nil && slices.Contains(cfg.Adapter.BridgeCmd, "adapter-synthetic")
}

func classifySchedulerFault(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if ctx != nil && ctx.Err() != nil {
		return err
	}
	switch {
	case scheduler.IsPreflightError(err):
		return fmt.Errorf("%w: host guard blocked GPU eval: %w", adapter.ErrInfra, err)
	case scheduler.IsSetupLockError(err):
		return fmt.Errorf("%w: GPU %w", adapter.ErrSetup, err)
	case scheduler.IsSlotLockError(err):
		return fmt.Errorf("%w: GPU lock: %w", adapter.ErrInfra, err)
	default:
		return err
	}
}

// RunScreenWithScheduler executes CPU-only pre-lock stages (readSources, lintT0, loadBaseline,
// precompileBeforeLock) outside the GPU slot, and enters the unified L1 scheduler only before
// GPU stages (T1 -> T2) so T0 rejects and CPU compile failures incur zero GPU lock wait.
func RunScreenWithScheduler(cfg ScreenConfig, sched *scheduler.Scheduler, preflightIDs ...string) (rep ScreenReport, err error) {
	if err := cfg.withDefaults(); err != nil {
		return ScreenReport{}, err
	}
	if cfg.OutputDir != "" {
		if err := os.MkdirAll(cfg.OutputDir, 0o755); err != nil {
			return ScreenReport{}, err
		}
	}
	cacheRoot := cfg.SharedCacheRoot
	if cacheRoot == "" {
		cacheRoot = filepath.Join(cfg.OutputDir, "caches")
	}
	if err := os.MkdirAll(cacheRoot, 0o755); err != nil {
		return ScreenReport{}, err
	}

	s := &screenRun{
		cfg:       cfg,
		cacheRoot: cacheRoot,
		rep: ScreenReport{
			PromotionStats: PromotionStats{Screened: 1},
		},
	}
	defer func() {
		if err != nil {
			return // the evaluation broke; there is no decision to replay
		}
		s.record()
		rep.RecordingError = s.rep.RecordingError
	}()

	tPreLock := time.Now()
	preLockStages := []func() (bool, error){
		s.readSources,
		s.lintT0,
		s.loadBaseline,
		s.precompileBeforeLock,
	}
	if done, perr := s.runStages(preLockStages); done || perr != nil {
		s.rep.PreLockCPUMillis = time.Since(tPreLock).Milliseconds()
		return s.rep, perr
	}
	s.rep.PreLockCPUMillis = time.Since(tPreLock).Milliseconds()

	postLockStages := []func() (bool, error){
		s.loadBaseline,
		s.compileImpact,
		s.shortCircuitIdentical,
		s.screenMicroT1,
		s.screenT1,
		s.gateT1,
		s.reuseBinary,
		s.benchmarkT2,
	}
	execLocked := func(lctx context.Context) error {
		if lctx != nil {
			s.cfg.Ctx = lctx
		}
		_, gerr := s.runStages(postLockStages)
		return gerr
	}

	effSched := sched
	if effSched == nil && !isSyntheticAdapter(cfg) {
		effSched = scheduler.Default()
	}
	if effSched != nil {
		waitPrefix := ""
		if effSched.Store != nil && cfg.CampaignID != "" {
			waitPrefix = fmt.Sprintf("screen-lock-%s-%d", cfg.CampaignID, time.Now().UTC().UnixNano())
		}
		_, serr := effSched.Submit(s.cfg.Ctx, scheduler.WorkItem{
			ID:             cfg.EpisodeID,
			CampaignID:     cfg.CampaignID,
			Kind:           scheduler.ResourceGPU,
			Slot:           scheduler.SlotForDevice(cfg.DeviceIndex),
			LockWaitPrefix: waitPrefix,
			Preflight:      preflightIDs,
			Execute:        execLocked,
		})
		err = classifySchedulerFault(s.cfg.Ctx, serr)
	} else {
		err = execLocked(s.cfg.Ctx)
	}
	return s.rep, err
}
