package store

import (
	"path/filepath"
	"testing"
	"time"
)

func TestGPULockWaitAccountingAndLegacyCompat(t *testing.T) {
	ctx := t.Context()
	dbPath := filepath.Join(t.TempDir(), "campaigns.db")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, Campaign{ID: "lw-camp"}); err != nil {
		t.Fatal(err)
	}
	started := time.Now().UTC().Add(-10 * time.Second).Format(time.RFC3339Nano)
	maxWall := int64(12000)
	maxGPU := int64(5000)
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "lw-camp",
		BaselineSHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		MaxWallMillis:  &maxWall,
		MaxGPUMillis:   &maxGPU,
		StartedAt:      started,
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, Submission{
		CampaignID:   "lw-camp",
		DedupKey:     "k1",
		Purpose:      "score",
		SourceSHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
		SourceExt:    ".py",
		State:        SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sub.ID, SubmissionOutcome{
		State:             SubmissionDone,
		GPUMillis:         1200,
		GPULockWaitMillis: 4500,
		ResultJSON:        "{}",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID:           "inspect-wait-1",
		CampaignID:      "lw-camp",
		Kind:            "gpu",
		Slot:            GPULockWaitMeterSlot,
		State:           "SUCCEEDED",
		PreflightStatus: "lock_wait",
		DurationMs:      1500,
	}); err != nil {
		t.Fatal(err)
	}
	// Verify cross-connection persistence after reopen.
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	gotSub, err := reopened.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if gotSub.GPULockWaitMillis != 4500 || gotSub.GPUMillis != 1200 {
		t.Fatalf("got sub gpu=%d lock_wait=%d, want 1200 / 4500", gotSub.GPUMillis, gotSub.GPULockWaitMillis)
	}
	u, err := reopened.GetCampaignUsage(ctx, "lw-camp")
	if err != nil {
		t.Fatal(err)
	}
	if u.GPULockWaitMillis != 6000 {
		t.Fatalf("got GPULockWaitMillis=%d, want 6000 (4500 sub + 1500 sched)", u.GPULockWaitMillis)
	}
	if u.GPUMillis != 1200 {
		t.Fatalf("got GPUMillis=%d, want 1200", u.GPUMillis)
	}
	// Raw wall ~10000ms minus 6000ms lock wait -> net wall ~4000ms (well below 8000ms cap).
	if u.WallMillis < 3500 || u.WallMillis > 6000 {
		t.Fatalf("got net WallMillis=%d, want ~4000ms", u.WallMillis)
	}

	// Simulate an older DB lacking gpu_lock_wait_ms and open it strictly read-only.
	legacyPath := filepath.Join(t.TempDir(), "legacy.db")
	ldb, err := Open(legacyPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := ldb.CreateCampaign(ctx, Campaign{ID: "old"}); err != nil {
		t.Fatal(err)
	}
	if err := ldb.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "old",
		BaselineSHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		StartedAt:      started,
	}); err != nil {
		t.Fatal(err)
	}
	osub, _, err := ldb.ReserveSubmission(ctx, Submission{
		CampaignID:   "old",
		DedupKey:     "ok1",
		Purpose:      "score",
		SourceSHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
		SourceExt:    ".py",
		State:        SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ldb.Raw().Exec(`ALTER TABLE campaign_submissions DROP COLUMN gpu_lock_wait_ms; PRAGMA user_version = 15;`); err != nil {
		t.Fatal(err)
	}
	_ = ldb.Close()

	ro, err := OpenReadOnly(legacyPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ro.Close()
	roSub, err := ro.GetSubmission(ctx, osub.ID)
	if err != nil || roSub.GPULockWaitMillis != 0 {
		t.Fatalf("legacy OpenReadOnly GetSubmission: sub=%+v err=%v", roSub, err)
	}
	roUsage, err := ro.GetCampaignUsage(ctx, "old")
	if err != nil || roUsage.GPULockWaitMillis != 0 {
		t.Fatalf("legacy OpenReadOnly GetCampaignUsage: u=%+v err=%v", roUsage, err)
	}
}
