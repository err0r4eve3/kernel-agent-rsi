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

	// Release holder after 180ms and assert both parent and child trackers record the wait.
	go func() {
		time.Sleep(180 * time.Millisecond)
		unlockHolder()
	}()
	var outer, inner atomic.Int64
	waitCtx := WithLockWaitTracker(WithLockWaitTracker(context.Background(), &outer), &inner)
	_, unlockWaiter, err := LockSlot(waitCtx, "gpu-7")
	if err != nil {
		t.Fatal(err)
	}
	unlockWaiter()
	if outer.Load() < 100 || inner.Load() < 100 || outer.Load() != inner.Load() {
		t.Fatalf("expected chained trackers >= 100ms and equal, got outer=%d inner=%d", outer.Load(), inner.Load())
	}
}
