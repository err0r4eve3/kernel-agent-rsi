package campaign

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLedgerStopVoidsRunningAndQueuedAndDeadWorkerClosesStaleSchedulerJobs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(tmp, "base.c")
	if err := os.WriteFile(basePath, []byte("int k(int x){return x;}\n"), 0o644); err != nil {
		_ = db.Close()
		t.Fatal(err)
	}
	campDir := filepath.Join(tmp, "c-stop")
	l, err := StartLedger(ctx, db, StartOptions{
		ID:           "c-stop",
		Dir:          campDir,
		BaselinePath: basePath,
		SealFiles:    []string{basePath},
		ConfigJSON:   "{}",
	})
	if err != nil {
		_ = db.Close()
		t.Fatalf("StartLedger: %v", err)
	}
	t.Cleanup(func() { cleanupLedgerWorkers(t, l, db) })
	l.WorkerCmd = []string{"/bin/sh", "-c", "sleep 30"}
	cand1 := filepath.Join(tmp, "c1.c")
	cand2 := filepath.Join(tmp, "c2.c")
	_ = os.WriteFile(cand1, []byte("int k(int x){return x+1;}\n"), 0o644)
	_ = os.WriteFile(cand2, []byte("int k(int x){return x+2;}\n"), 0o644)

	s1, _, err := l.Submit(ctx, SubmitRequest{Path: cand1, Purpose: PurposeScore, ParentID: "root"})
	if err != nil {
		t.Fatalf("Submit s1: %v", err)
	}
	s2, _, err := l.Submit(ctx, SubmitRequest{Path: cand2, Purpose: PurposeScore, ParentID: "root"})
	if err != nil {
		t.Fatalf("Submit s2: %v", err)
	}
	// Claim s1 into running state and record a RUNNING scheduler job.
	if _, _, err := db.ClaimNextSubmission(ctx, "c-stop", "dead-worker-job"); err != nil {
		t.Fatalf("ClaimNextSubmission: %v", err)
	}
	if err := db.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID: "sched-1", CampaignID: "c-stop", Kind: "gpu", Slot: "slot-0", State: "RUNNING",
	}); err != nil {
		t.Fatalf("UpsertSchedulerJob: %v", err)
	}

	// Stop must void BOTH running s1 and queued s2 without charging submissions or gpu_ms, and close stale scheduler jobs.
	if err := l.Stop(ctx, "user_cancelled"); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	got1, _ := db.GetSubmission(ctx, s1.ID)
	got2, _ := db.GetSubmission(ctx, s2.ID)
	if got1.State != store.SubmissionVoid || got2.State != store.SubmissionVoid {
		t.Fatalf("expected running s1 and queued s2 to be voided on Stop, got s1=%s s2=%s", got1.State, got2.State)
	}
	usage, err := db.GetCampaignUsage(ctx, "c-stop")
	if err != nil || usage.Submissions != 0 || usage.GPUMillis != 0 {
		t.Fatalf("expected 0 billed usage after Stop void, got %+v (err=%v)", usage, err)
	}
	sjobs, _ := db.ListSchedulerJobs(ctx, "c-stop", 10)
	if len(sjobs) != 1 || sjobs[0].State != "FAILED" {
		t.Fatalf("expected RUNNING scheduler job to be closed FAILED on Stop, got %+v", sjobs)
	}
}
