package adapter

import (
	"context"
	"errors"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const (
	gpuLockDirEnv  = proc.GPULockDirEnv
	gpuLockHeldEnv = proc.GPULockHeldEnv
)

func lockFile(ctx context.Context, path string) (func(), error) {
	return proc.LockFile(ctx, path)
}

func gpuLockDir() (string, error) {
	return proc.ResolveLockDir("")
}

// HeldEnv tells child processes which devices are already locked on their behalf.
func HeldEnv(ctx context.Context) []string {
	return proc.HeldSlotsEnv(ctx)
}

// LockDevice gives the caller exclusive use of one GPU across goroutines and processes of
// this user. The returned context must be used for work done under the lock, which makes
// nested locking of the same device a no-op.
func LockDevice(ctx context.Context, device int) (context.Context, func(), error) {
	lctx, unlock, err := proc.LockSlot(ctx, "", strconv.Itoa(device))
	if err != nil {
		if ctx != nil && ctx.Err() != nil {
			return ctx, nil, err
		}
		if strings.Contains(err.Error(), "lock dir") {
			return ctx, nil, setupf("GPU %w", err)
		}
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
			return ctx, nil, infraf("GPU lock: %w", err)
		}
		return ctx, nil, err
	}
	return lctx, unlock, nil
}
