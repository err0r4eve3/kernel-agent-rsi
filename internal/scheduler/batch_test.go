package scheduler

import (
	"context"
	"errors"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestRunExclusiveBatchBoundsConcurrencyLocksSlotsAndPersistsReceipt(t *testing.T) {
	db, err := store.Open(filepath.Join(t.TempDir(), "batch.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	sched := New(probe.NewRegistry(), db)
	var active atomic.Int32
	var maxActive atomic.Int32

	okCount, err := sched.RunExclusiveBatch(
		context.Background(),
		"c-batch",
		[]string{"slot-1", "slot-0", "slot-1"},
		2,
		5,
		func(bctx context.Context, idx int) error {
			cur := active.Add(1)
			for {
				prev := maxActive.Load()
				if cur <= prev || maxActive.CompareAndSwap(prev, cur) {
					break
				}
			}
			// Verify slot-0 and slot-1 are held exclusively while batch tasks execute.
			shortCtx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
			_, unlock, lerr := proc.LockSlot(shortCtx, "slot-0")
			cancel()
			if lerr == nil {
				unlock()
				t.Errorf("expected slot-0 to be locked by RunExclusiveBatch")
			}
			time.Sleep(20 * time.Millisecond)
			active.Add(-1)
			if idx == 3 {
				return errors.New("compile failed")
			}
			return bctx.Err()
		},
	)
	if err != nil {
		t.Fatalf("RunExclusiveBatch: %v", err)
	}
	if okCount != 4 {
		t.Fatalf("expected 4 succeeded tasks out of 5, got %d", okCount)
	}
	if got := maxActive.Load(); got < 1 || got > 2 {
		t.Fatalf("expected bounded concurrency in [1,2], got %d", got)
	}
	jobs, err := db.ListSchedulerJobs(context.Background(), "c-batch", 5)
	if err != nil || len(jobs) != 1 || jobs[0].Kind != string(ResourceGPU) || jobs[0].State != "SUCCEEDED" {
		t.Fatalf("expected 1 SUCCEEDED batch GPU scheduler_job, got %+v err=%v", jobs, err)
	}
}

func TestSubmitLockTimeoutAndWaitSpanPersistence(t *testing.T) {
	db, err := store.Open(filepath.Join(t.TempDir(), "wait.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	_, release, err := proc.LockSlot(context.Background(), "slot-7")
	if err != nil {
		t.Fatalf("LockSlot: %v", err)
	}

	sched := New(probe.NewRegistry(), db)
	ran := false
	rec, err := sched.Submit(context.Background(), WorkItem{
		ID:             "timeout-job",
		CampaignID:     "c-wait",
		Kind:           ResourceGPU,
		Slot:           "slot-7",
		LockTimeout:    80 * time.Millisecond,
		LockWaitPrefix: "c-wait-timeout-lock",
		Execute: func(_ context.Context) error {
			ran = true
			return nil
		},
	})
	if !errors.Is(err, ErrLockTimeout) || ran {
		release()
		t.Fatalf("expected ErrLockTimeout without execution; ran=%v err=%v", ran, err)
	}
	if rec.LockWaitMs < 40 || rec.State != "FAILED" {
		release()
		t.Fatalf("expected non-zero LockWaitMs and FAILED receipt, got %+v", rec)
	}

	// Now release slot-7 60ms after the job starts to wait, and verify an acquired job records non-zero LockWaitMs
	// without carrying any short lock-wait deadline into Execute.
	waitCtx := proc.WithLockContendedHook(context.Background(), func(string) { time.AfterFunc(60*time.Millisecond, release) })
	rec2, err := sched.Submit(waitCtx, WorkItem{
		ID:             "acquired-job",
		CampaignID:     "c-wait",
		Kind:           ResourceProfile,
		Slot:           "slot-7",
		LockTimeout:    500 * time.Millisecond,
		LockWaitPrefix: "c-wait-acquired-lock",
		Execute: func(runCtx context.Context) error {
			if _, hasDeadline := runCtx.Deadline(); hasDeadline {
				return errors.New("LockTimeout deadline leaked into Execute context")
			}
			return nil
		},
	})
	if err != nil || rec2.State != "SUCCEEDED" || rec2.LockWaitMs < 30 {
		t.Fatalf("expected SUCCEEDED receipt with non-zero LockWaitMs, got rec=%+v err=%v", rec2, err)
	}

	jobs, err := db.ListSchedulerJobs(context.Background(), "c-wait", 10)
	if err != nil || len(jobs) < 3 {
		t.Fatalf("expected scheduler_jobs + persisted lock-wait rows, got %+v err=%v", jobs, err)
	}
}
