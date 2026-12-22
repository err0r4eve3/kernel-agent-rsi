package funnel

import (
	"fmt"
	"slices"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// lockDevice holds the GPU for every remaining stage. The built-in synthetic adapter never
// touches a GPU.
func (s *screenRun) lockDevice() (bool, error) {
	cfg := &s.cfg
	if cfg.T1Resident == nil && cfg.Adapter != nil && slices.Contains(cfg.Adapter.BridgeCmd, "adapter-synthetic") {
		return false, nil
	}
	ctx, unlock, err := adapter.LockDevice(cfg.Ctx, cfg.DeviceIndex)
	if err != nil {
		return false, err
	}
	cfg.Ctx, s.unlock = ctx, unlock
	return false, nil
}

// controlCall classifies a failed control measurement: without a working control there is
// no verdict, so it is never the candidate's fault.
func (s *screenRun) controlCall(err error) error {
	if err == nil || s.cfg.Ctx.Err() != nil {
		return err
	}
	return fmt.Errorf("%w: control measurement failed: %w", adapter.ErrInfra, err)
}

// controlFault rejects a control result that cannot serve as a baseline.
func controlFault(caseID int, r adapter.MeasureResult) error {
	var what, diag string
	switch {
	case r.CompileOK != nil && !*r.CompileOK:
		what, diag = "compile", r.CompileStderr
	case r.SanitizerPassed != nil && !*r.SanitizerPassed:
		what, diag = "sanitizer", r.SanitizerStderr
	case !r.Correct:
		what, diag = "correctness check", r.CheckStderr
	default:
		return nil
	}
	return fmt.Errorf("%w: control failed %s on case=%d: %s", adapter.ErrInfra, what, caseID, diag)
}
