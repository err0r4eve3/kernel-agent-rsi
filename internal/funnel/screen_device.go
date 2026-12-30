package funnel

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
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

// RunScreenWithDevice executes CPU-only pre-lock stages (readSources, lintT0, loadBaseline,
// precompileBeforeLock) outside withDevice, and enters withDevice only before GPU stages
// (lockDevice -> T1 -> T2) so T0 rejects and CPU compile failures incur zero GPU lock wait.
func RunScreenWithDevice(cfg ScreenConfig, withDevice func(context.Context, func(context.Context) error) error) (rep ScreenReport, err error) {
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
		unlock:    func() {},
		cacheRoot: cacheRoot,
		rep: ScreenReport{
			PromotionStats: PromotionStats{Screened: 1},
		},
	}
	defer func() { s.unlock() }()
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
		s.lockDevice,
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
		defer func() {
			s.unlock()
			s.unlock = func() {}
		}()
		_, gerr := s.runStages(postLockStages)
		return gerr
	}
	if withDevice != nil {
		err = withDevice(s.cfg.Ctx, execLocked)
	} else {
		err = execLocked(s.cfg.Ctx)
	}
	return s.rep, err
}
