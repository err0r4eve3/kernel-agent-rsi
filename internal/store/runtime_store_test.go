package store

import (
	"context"
	"path/filepath"
	"sync"
	"testing"
)

func TestRuntimeStoreProbeEventsAndSchedulerJobs(t *testing.T) {
	t.Parallel()
	dbPath := filepath.Join(t.TempDir(), "runtime.db")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	var uv int
	if err := db.Raw().QueryRow("PRAGMA user_version").Scan(&uv); err != nil {
		t.Fatalf("user_version: %v", err)
	}
	if uv != SchemaVersion {
		t.Fatalf("expected user_version=%d, got %d", SchemaVersion, uv)
	}

	ctx := context.Background()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, err := db.RecordProbeEvent(ctx, ProbeEvent{
				ProbeID:    "host",
				Kind:       "host",
				Status:     "pass",
				Coverage:   "complete",
				Metrics:    map[string]any{"free_mem_mb": 4096 + idx},
				DurationMs: int64(idx),
			})
			if err != nil {
				t.Errorf("RecordProbeEvent %d: %v", idx, err)
			}
		}(i)
	}
	wg.Wait()

	evs, err := db.ListProbeEvents(ctx, "host", 10)
	if err != nil {
		t.Fatalf("ListProbeEvents: %v", err)
	}
	if len(evs) != 8 {
		t.Fatalf("expected 8 probe events, got %d", len(evs))
	}

	job := SchedulerJob{
		JobID:           "job-1",
		CampaignID:      "camp-a",
		Kind:            "gpu",
		Slot:            "slot-0",
		State:           "QUEUED",
		PreflightStatus: "pass",
	}
	if err := db.UpsertSchedulerJob(ctx, job); err != nil {
		t.Fatalf("UpsertSchedulerJob queued: %v", err)
	}
	job.State = "SUCCEEDED"
	job.DurationMs = 42
	if err := db.UpsertSchedulerJob(ctx, job); err != nil {
		t.Fatalf("UpsertSchedulerJob succeeded: %v", err)
	}
	jobs, err := db.ListSchedulerJobs(ctx, "camp-a", 10)
	if err != nil {
		t.Fatalf("ListSchedulerJobs: %v", err)
	}
	if len(jobs) != 1 || jobs[0].State != "SUCCEEDED" || jobs[0].DurationMs != 42 {
		t.Fatalf("unexpected jobs: %+v", jobs)
	}
}
