package adapter

import (
	"os"
	"strconv"
	"time"
)

// adapterMargin covers bridge start-up and lock waits on top of the step budgets.
const adapterMargin = 30 * time.Second

// callTimeout bounds one bridge invocation: the request value, then
// KARSI_ADAPTER_TIMEOUT_SEC, then the sum of the spec's step budgets.
func (r *Runner) callTimeout(requested time.Duration, call bridgeCall) time.Duration {
	if requested > 0 {
		return requested
	}
	if v, err := strconv.Atoi(os.Getenv("KARSI_ADAPTER_TIMEOUT_SEC")); err == nil && v > 0 {
		return time.Duration(v) * time.Second
	}
	_, _, spec, ok := r.bridgeSpec()
	if !ok {
		return DefaultAdapterTimeout
	}
	step := time.Duration(spec.TimeoutSec) * time.Second
	if step <= 0 {
		step = DefaultAdapterTimeout
	}
	// compile, then candidate preflight, reference, check and sanitizer per case
	steps := 1 + 4*call.cases
	if call.samples > 0 {
		if len(spec.FlushCmd) > 0 && call.timingMode == "cold" {
			steps += 2 * call.samples * call.cases
		} else {
			steps += call.cases
		}
	}
	return time.Duration(steps)*step + adapterMargin
}
