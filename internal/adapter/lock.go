package adapter

import (
	"context"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

// ClassifySchedulerError maps unified L1 scheduler preflight and slot-lock failures into
// canonical adapter infrastructure/setup error categories so broken lock directories or
// busy hosts are never mischarged to a candidate kernel.
func ClassifySchedulerError(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	if ctx != nil && ctx.Err() != nil {
		return err
	}
	switch {
	case scheduler.IsPreflightError(err):
		return infraf("host guard blocked GPU eval: %w", err)
	case scheduler.IsSetupLockError(err):
		return setupf("GPU %w", err)
	case scheduler.IsSlotLockError(err):
		return infraf("GPU lock: %w", err)
	default:
		return err
	}
}

// LockDevice delegates per-device GPU slot locking to the canonical L1 internal/scheduler
// while classifying setup and lock errors into adapter fault categories.
func LockDevice(ctx context.Context, device int) (context.Context, func(), error) {
	lctx, unlock, err := scheduler.LockDevice(ctx, device)
	if err != nil {
		return ctx, nil, ClassifySchedulerError(ctx, err)
	}
	return lctx, unlock, nil
}
