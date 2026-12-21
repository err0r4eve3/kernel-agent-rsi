package scheduler

import (
	"context"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestSubmitBatchMultiSlotParallelAndReceipts(t *testing.T) {
	db, err := store.Open(filepath.Join(t.TempDir(), "s.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	if err := db.EnsureCampaign(context.Background(), "c1", "c1"); err != nil {
		t.Fatalf("EnsureCampaign: %v", err)
	}

	sched := New(probe.NewRegistry(), nil, nil, db)

	var inFlight atomic.Int32
	var maxInFlight atomic.Int32
	makeItem := func(id string) WorkItem {
		return WorkItem{
			ID:         id,
			CampaignID: "c1",
			Kind:       ResourceGPU,
			Execute: func(_ context.Context) error {
				cur := inFlight.Add(1)
				for {
					prev := maxInFlight.Load()
					if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
						break
					}
				}
				time.Sleep(60 * time.Millisecond)
				inFlight.Add(-1)
				return nil
			},
		}
	}

	items := []WorkItem{makeItem("j1"), makeItem("j2"), makeItem("j3"), makeItem("j4")}
	start := time.Now()
	recs, errs := sched.SubmitBatch(context.Background(), items, []string{"slot-0", "slot-1"})
	elapsed := time.Since(start)

	for i := range items {
		if errs[i] != nil {
			t.Fatalf("item %d err: %v", i, errs[i])
		}
		if recs[i].State != "SUCCEEDED" {
			t.Fatalf("item %d state=%s want=SUCCEEDED", i, recs[i].State)
		}
	}
	if maxInFlight.Load() != 2 {
		t.Fatalf("expected maxInFlight=2 across 2 slots, got %d", maxInFlight.Load())
	}
	if elapsed >= 220*time.Millisecond {
		t.Fatalf("expected parallel overlap (<220ms for 4x60ms on 2 slots), took %v", elapsed)
	}

	jobs, err := db.ListSchedulerJobs(context.Background(), "c1", 10)
	if err != nil || len(jobs) != 4 {
		t.Fatalf("expected 4 persisted jobs, got len=%d err=%v", len(jobs), err)
	}

	// Verify SubmitCompileAsync.
	ch := sched.SubmitCompileAsync(context.Background(), func(_ context.Context) error {
		time.Sleep(10 * time.Millisecond)
		return nil
	})
	if err := <-ch; err != nil {
		t.Fatalf("SubmitCompileAsync err: %v", err)
	}
}
