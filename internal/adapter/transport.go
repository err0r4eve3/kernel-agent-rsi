package adapter

import (
	"context"
	"errors"
)

func isContextTermination(ctx context.Context, err error) bool {
	return (ctx != nil && ctx.Err() != nil) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

// Transport unifies persistent ResidentWorker execution, multi-case batch subprocesses,
// and single-case isolated subprocesses behind one execution abstraction with automatic
// resident-crash teardown and fallback.
type Transport struct {
	Runner      *Runner
	Resident    *ResidentWorker
	UseResident bool
	// Dropped is the error that ended the resident worker. From then on each request starts a process of its own, which
	// is slower, so the report must name the reason.
	Dropped error
}

// NewTransport constructs an execution transport over runner and optional resident worker.
// When useResident is false and resident is non-nil, ReleaseResident closes the worker so
// cached GPU allocations are freed before isolated subprocesses run on the same device.
func NewTransport(runner *Runner, resident *ResidentWorker, useResident bool) *Transport {
	t := &Transport{
		Runner:      runner,
		Resident:    resident,
		UseResident: useResident && resident != nil,
	}
	if !useResident && resident != nil {
		_ = resident.Close()
	}
	return t
}

// ResidentActive reports whether requests currently route to a live ResidentWorker.
func (t *Transport) ResidentActive() bool {
	return t != nil && t.UseResident && t.Resident != nil
}

// SupportsBatch reports whether multi-case batching is available for nCases.
func (t *Transport) SupportsBatch(nCases int) bool {
	if t == nil || nCases <= 1 {
		return false
	}
	return t.ResidentActive() || (t.Runner != nil && t.Runner.SupportsMultiCase)
}

// dropResident closes the resident worker after err and sends each later request to Runner.
func (t *Transport) dropResident(err error) {
	_ = t.Resident.Close()
	t.UseResident, t.Dropped = false, err
}

// MeasureOne measures a single (source, case) pair, falling back cleanly from ResidentWorker
// to isolated Runner subprocess execution if the resident worker crashes or errors.
func (t *Transport) MeasureOne(req MeasureRequest) (MeasureResult, error) {
	if t.ResidentActive() {
		r, rerr := t.Resident.Measure(req)
		if rerr == nil || isContextTermination(req.Ctx, rerr) {
			return r, rerr
		}
		t.dropResident(rerr)
	}
	return t.Runner.Measure(req)
}

// TryBatchMeasure executes one multi-case T1 batch when supported. If ResidentWorker fails
// (other than caller context cancellation), it closes the resident worker and returns a nil
// batch so per-case MeasureOne handles fallback.
func (t *Transport) TryBatchMeasure(req MultiMeasureRequest) (res map[int]MeasureResult, calls int, multiBatches int, err error) {
	if len(req.Cases) <= 1 {
		return nil, 0, 0, nil
	}
	if t.ResidentActive() {
		mres, merr := t.Resident.MeasureMulti(req)
		if merr == nil {
			return mres, 1, 1, nil
		}
		if isContextTermination(req.Ctx, merr) {
			return nil, 0, 0, merr
		}
		t.dropResident(merr)
		return nil, 0, 0, nil
	}
	if t.Runner != nil && t.Runner.SupportsMultiCase {
		mres, merr := t.Runner.MeasureMulti(req)
		if merr != nil {
			return nil, 0, 0, merr
		}
		return mres, 1, 1, nil
	}
	return nil, 0, 0, nil
}

// PreflightBatchT2 executes T2 multi-case preflight (2-sample warm preflight on ResidentWorker,
// or isolated PreflightMulti on Runner). When ResidentWorker fails (other than caller context
// cancellation), it releases the worker and reports fellBack=true so the caller restarts T2 cleanly.
func (t *Transport) PreflightBatchT2(req MultiMeasureRequest) (res map[int]MeasureResult, fellBack bool, err error) {
	if t.ResidentActive() {
		rreq := req
		rreq.Samples = 2
		mres, rerr := t.Resident.MeasureMulti(rreq)
		if rerr != nil {
			if isContextTermination(req.Ctx, rerr) {
				return nil, false, rerr
			}
			t.dropResident(rerr)
			return nil, true, rerr
		}
		return mres, false, nil
	}
	mres, err := t.Runner.PreflightMulti(req)
	return mres, false, err
}

// TimeBatchT2 executes one multi-case paired timing slot across ResidentWorker or Runner.
func (t *Transport) TimeBatchT2(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	if t.ResidentActive() {
		return t.Resident.MeasureMulti(req)
	}
	return t.Runner.MeasureMulti(req)
}
