package store

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func TestConcurrentGPULockWaitIntervalUnionNeverOverSubtractsWallClock(t *testing.T) {
	t.Setenv(proc.GPULockDirEnv, t.TempDir())
	ctx := t.Context()
	dbPath := filepath.Join(t.TempDir(), "union.db")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}

	campStart := time.Now().UTC()
	if err := db.CreateCampaign(ctx, Campaign{ID: "union-camp"}); err != nil {
		t.Fatal(err)
	}
	maxWall := int64(10_000)
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "union-camp",
		BaselineSHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		MaxWallMillis:  &maxWall,
		StartedAt:      campStart.Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatal(err)
	}

	// Simulate 160ms of genuine agent thinking BEFORE GPU contention starts.
	time.Sleep(160 * time.Millisecond)

	// External holder occupies slot "union-0" until 3 concurrent campaign tasks (2 submissions + 1 auxiliary
	// sweep/profile job) have all been blocked on the same lock for 260ms.
	_, unlockHolder, err := proc.LockSlot(context.Background(), "union-0")
	if err != nil {
		t.Fatal(err)
	}

	subs := make([]Submission, 2)
	for i := range subs {
		sub, _, rerr := db.ReserveSubmission(ctx, Submission{
			CampaignID:   "union-camp",
			DedupKey:     fmt.Sprintf("k-%d", i),
			Purpose:      "quick",
			SourceSHA256: fmt.Sprintf("%064d", i+1),
			SourceExt:    ".py",
			State:        SubmissionQueued,
		})
		if rerr != nil {
			unlockHolder()
			t.Fatal(rerr)
		}
		subs[i] = sub
	}

	var wg sync.WaitGroup
	wg.Add(3)
	var waiting atomic.Int32
	waitCtx := proc.WithLockContendedHook(ctx, func(string) {
		if waiting.Add(1) == 3 {
			time.AfterFunc(260*time.Millisecond, unlockHolder)
		}
	})

	for i := 0; i < 2; i++ {
		idx := i
		go func() {
			defer wg.Done()
			var waited atomic.Int64
			tctx := proc.WithLockWaitTracker(waitCtx, &waited)
			_, unlock, lerr := proc.LockSlot(tctx, "union-0")
			if lerr != nil {
				t.Errorf("sub %d lock: %v", idx, lerr)
				return
			}
			time.Sleep(20 * time.Millisecond)
			unlock()
			spans := proc.CompletedLockWaitSpans(tctx)
			if len(spans) == 0 {
				t.Errorf("sub %d expected non-empty lock wait spans", idx)
				return
			}
			if rerr := db.RecordGPULockWaitSpans(ctx, "union-camp", "sub-lock-"+subs[idx].ID, subs[idx].ID, spans); rerr != nil {
				t.Errorf("sub %d RecordGPULockWaitSpans: %v", idx, rerr)
				return
			}
			if _, ferr := db.FinishSubmission(ctx, subs[idx].ID, SubmissionOutcome{
				State:             SubmissionDone,
				GPUMillis:         20,
				GPULockWaitMillis: waited.Load(),
				ResultJSON:        "{}",
			}); ferr != nil {
				t.Errorf("sub %d FinishSubmission: %v", idx, ferr)
				return
			}
		}()
	}

	go func() {
		defer wg.Done()
		var waited atomic.Int64
		tctx := proc.WithLockWaitTracker(waitCtx, &waited)
		_, unlock, lerr := proc.LockSlot(tctx, "union-0")
		if lerr != nil {
			t.Errorf("sweep lock: %v", lerr)
			return
		}
		time.Sleep(20 * time.Millisecond)
		unlock()
		spans := proc.CompletedLockWaitSpans(tctx)
		if len(spans) == 0 {
			t.Errorf("sweep expected non-empty lock wait spans")
			return
		}
		if rerr := db.RecordGPULockWaitSpans(ctx, "union-camp", "sweep-lock", "", spans); rerr != nil {
			t.Errorf("sweep RecordGPULockWaitSpans: %v", rerr)
			return
		}
		if perr := db.RecordProfileGPUMillis(ctx, "union-camp", "prof-1", 35); perr != nil {
			t.Errorf("sweep RecordProfileGPUMillis: %v", perr)
			return
		}
	}()

	wg.Wait()

	// Also record a confirmation run to verify ConfirmGPUMillis is tracked separately from search GPUMillis.
	csub, _, err := db.ReserveSubmission(ctx, Submission{
		CampaignID:   "union-camp",
		DedupKey:     "confirm-1",
		Purpose:      PurposeConfirm,
		SourceSHA256: fmt.Sprintf("%064d", 99),
		SourceExt:    ".py",
		State:        SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, csub.ID, SubmissionOutcome{
		State:      SubmissionDone,
		GPUMillis:  777,
		ResultJSON: "{}",
	}); err != nil {
		t.Fatal(err)
	}

	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()

	// Verify all 3 lock-wait sources (sub0, sub1, sweep) persisted spans into scheduler_jobs.
	for _, prefix := range []string{"sub-lock-" + subs[0].ID + "-%", "sub-lock-" + subs[1].ID + "-%", "sweep-lock-%"} {
		var cnt int
		if err := reopened.Raw().QueryRowContext(ctx,
			`SELECT COUNT(*) FROM scheduler_jobs WHERE campaign_id = 'union-camp' AND preflight_status = ? AND job_id LIKE ?`,
			LockWaitSpanPreflight, prefix).Scan(&cnt); err != nil {
			t.Fatalf("query persisted lock wait spans for %q: %v", prefix, err)
		}
		if cnt == 0 {
			t.Fatalf("expected persisted lock wait span for %q, got 0", prefix)
		}
	}

	u, err := reopened.GetCampaignUsage(ctx, "union-camp")
	if err != nil {
		t.Fatal(err)
	}
	// Scalar sum of the 3 concurrent waits would be > 780ms (over-subtracting the 160ms pre-wait thinking time!).
	// Interval union must stay bounded to the true ~260-320ms physical contention window, preserving >=140ms net WallMillis.
	if u.GPULockWaitMillis < 220 || u.GPULockWaitMillis > 420 {
		t.Fatalf("expected deduplicated interval-union GPULockWaitMillis in [220, 420], got %d (raw_wall=%d net_wall=%d)",
			u.GPULockWaitMillis, u.RawWallMillis, u.WallMillis)
	}
	if u.WallMillis < 130 {
		t.Fatalf("expected pre-contention 160ms thinking wall time to survive without over-subtraction, got WallMillis=%d (raw=%d wait=%d)",
			u.WallMillis, u.RawWallMillis, u.GPULockWaitMillis)
	}
	if u.GPUMillis != 75 {
		t.Fatalf("expected search GPUMillis = 20+20+35 = 75, got %d", u.GPUMillis)
	}
	if u.ConfirmGPUMillis != 777 {
		t.Fatalf("expected separate ConfirmGPUMillis = 777, got %d", u.ConfirmGPUMillis)
	}
}
