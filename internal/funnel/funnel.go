package funnel

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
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

	cache           *BaselineCache
	ctrlSHA         string
	envFP           string
	precompiledCtrl map[int]adapter.MeasureResult
	precompiledCand map[int]adapter.MeasureResult

	t1Rejected     bool
	t1RejectReason string

	effectiveProcs   int
	confirmFullProcs int
	fastPathHuge     bool
	schedule         []int
	paired           []*pairedCase
	rows             []map[string]any
	vres             verify.VerdictResponse
	usedOpts         verify.VerdictOptions
	residentT2       bool           // T2 runs in the resident worker
	multiT2          bool           // T2 times all cases in one process; top-ups must use the same path
	candSigs         map[int]string // native signature per case, from T1
}

// RunScreen executes the T0 -> T1 (cached + UQ early-stop) -> T2 (fresh ABBA/BAAB) funnel.
func RunScreen(cfg ScreenConfig) (rep ScreenReport, err error) {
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
	// Each stage returns done=true when the screen ends there.
	for _, stage := range []func() (bool, error){
		s.readSources,
		s.lintT0,
		s.loadBaseline,
		s.precompileBeforeLock,
		s.lockDevice,
		s.loadBaseline,
		s.compileImpact,
		s.shortCircuitIdentical,
		s.screenMicroT1,
		s.screenT1,
		s.gateT1,
		s.reuseBinary,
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
