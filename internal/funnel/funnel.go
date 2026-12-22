package funnel

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// screenRun carries the state shared by the stages of one RunScreen call.
type screenRun struct {
	cfg       ScreenConfig
	rep       ScreenReport
	cacheRoot string
	unlock    func() // releases the GPU lock
	ctrlBytes []byte
	candBytes []byte

	cache   *BaselineCache
	ctrlSHA string
	envFP   string

	t1Rejected     bool
	t1RejectReason string

	effectiveProcs int
	fastPathHuge   bool
	schedule       []int
	paired         []*pairedCase
	rows           []map[string]any
	vres           verify.VerdictResponse
}

// RunScreen executes the T0 -> T1 (cached + UQ early-stop) -> T2 (fresh ABBA/BAAB) funnel.
func RunScreen(cfg ScreenConfig) (ScreenReport, error) {
	if err := cfg.withDefaults(); err != nil {
		return ScreenReport{}, err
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
	// Each stage returns done=true when the screen ends there.
	for _, stage := range []func() (bool, error){
		s.readSources,
		s.lintT0,
		s.lockDevice,
		s.compileImpact,
		s.loadBaseline,
		s.shortCircuitIdentical,
		s.screenT1,
		s.gateT1,
		s.benchmarkT2,
	} {
		if err := s.cfg.Ctx.Err(); err != nil {
			return s.rep, fmt.Errorf("screen canceled: %w", err)
		}
		done, err := stage()
		if cerr := s.cfg.Ctx.Err(); err != nil && cerr != nil && !errors.Is(err, cerr) {
			err = fmt.Errorf("screen canceled: %w (%v)", cerr, err)
		}
		if done || err != nil {
			return s.rep, err
		}
	}
	return s.rep, nil
}
