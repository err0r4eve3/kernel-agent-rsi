package adapter

import (
	"context"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

// LockDevice delegates per-device GPU slot locking to the canonical L1 internal/scheduler
// while classifying setup and lock errors into adapter fault categories.
func LockDevice(ctx context.Context, device int) (context.Context, func(), error) {
	lctx, unlock, err := scheduler.LockDevice(ctx, device)
	if err != nil {
		if scheduler.IsSetupLockError(err) {
			return ctx, nil, setupf("GPU %w", err)
		}
		if scheduler.IsSlotLockError(err) {
			return ctx, nil, infraf("GPU lock: %w", err)
		}
		return ctx, nil, err
	}
	return lctx, unlock, nil
}
