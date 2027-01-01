package proc

import (
	"context"
	"sync/atomic"
	"testing"
	"time"
)

func TestWithLockWaitTrackerMeasuresContention(t *testing.T) {
	t.Setenv(GPULockDirEnv, t.TempDir())
	holderCtx, unlockHolder, err := LockSlot(context.Background(), "slot-7")
	if err != nil {
		t.Fatal(err)
	}
	// Re-entrant acquisition on holderCtx must add 0 wait.
	var reentWait atomic.Int64
	_, unlockReent, err := LockSlot(WithLockWaitTracker(holderCtx, &reentWait), "7")
	if err != nil {
		t.Fatal(err)
	}
	unlockReent()
	if reentWait.Load() != 0 {
		t.Fatalf("expected 0 wait on re-entrant LockSlot, got %d ms", reentWait.Load())
	}

	// Release holder 220ms after the wait starts and assert live mid-wait increments occur BEFORE unlock (so Ledger
	// net-wall watchdogs never false-void an evaluation still queued on LockSlot).
	var outer, inner, midSample atomic.Int64
	hookCtx := WithLockContendedHook(context.Background(), func(string) {
		time.AfterFunc(220*time.Millisecond, func() {
			midSample.Store(outer.Load())
			unlockHolder()
		})
	})
	waitCtx := WithLockWaitTracker(WithLockWaitTracker(hookCtx, &outer), &inner)
	_, unlockWaiter, err := LockSlot(waitCtx, "gpu-7")
	if err != nil {
		t.Fatal(err)
	}
	unlockWaiter()
	if midSample.Load() <= 0 {
		t.Fatalf("expected live mid-wait tracker > 0ms while LockSlot still blocked, got %d ms", midSample.Load())
	}
	if outer.Load() < 150 || inner.Load() < 150 || outer.Load() != inner.Load() {
		t.Fatalf("expected chained trackers >= 150ms and equal, got outer=%d inner=%d", outer.Load(), inner.Load())
	}
}
