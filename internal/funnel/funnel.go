package funnel

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// screenRun carries the state shared by the stages of one RunScreen call.
type screenRun struct {
	cfg       ScreenConfig
	rep       ScreenReport
	cacheRoot string
	ctrlBytes []byte
	candBytes []byte

	cache           *BaselineCache
	ctrlSHA         string
	baseEnvFP       string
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
	residentT2       bool               // T2 runs in the resident worker
	multiT2          bool               // T2 times all cases in one process; top-ups must use the same path
	t1Trans          *adapter.Transport // unified T1 transport
	t2Trans          *adapter.Transport // unified T2 transport
	candSigs         map[int]string     // native signature per case, from T1
	ctrlOracleOut    map[int][]float64  // control oracle sampled outputs per case, from T1
}

// RunScreen executes the T0 -> T1 (cached + UQ early-stop) -> T2 (fresh ABBA/BAAB) funnel.
func RunScreen(cfg ScreenConfig) (rep ScreenReport, err error) {
	return RunScreenWithScheduler(cfg, nil)
}
