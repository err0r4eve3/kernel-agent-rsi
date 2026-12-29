package store

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestVacuumAndPruneTelemetry(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "gc.db")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	oldTS := time.Now().UTC().Add(-15 * 24 * time.Hour).Format(time.RFC3339Nano)
	freshTS := time.Now().UTC().Format(time.RFC3339Nano)
	bigPayload := strings.Repeat("telemetry-payload-", 400)

	for i := 0; i < 40; i++ {
		if _, err := db.RecordProbeEvent(ctx, ProbeEvent{
			ProbeID:   "host",
			Kind:      "host",
			Status:    "pass",
			Reasons:   []string{bigPayload},
			CreatedAt: oldTS,
		}); err != nil {
			t.Fatalf("RecordProbeEvent old: %v", err)
		}
	}
	if _, err := db.RecordProbeEvent(ctx, ProbeEvent{
		ProbeID:   "host",
		Kind:      "host",
		Status:    "pass",
		CreatedAt: freshTS,
	}); err != nil {
		t.Fatalf("RecordProbeEvent fresh: %v", err)
	}

	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID:     "job-old-done",
		Kind:      "gpu",
		State:     "SUCCEEDED",
		ErrorText: bigPayload,
		CreatedAt: oldTS,
		UpdatedAt: oldTS,
	}); err != nil {
		t.Fatalf("UpsertSchedulerJob old done: %v", err)
	}
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID:     "job-old-running",
		Kind:      "gpu",
		State:     "RUNNING",
		CreatedAt: oldTS,
		UpdatedAt: oldTS,
	}); err != nil {
		t.Fatalf("UpsertSchedulerJob old running: %v", err)
	}

	dryRep, err := db.VacuumAndPruneTelemetry(ctx, 7, true)
	if err != nil {
		t.Fatalf("VacuumAndPruneTelemetry dryRun: %v", err)
	}
	if dryRep.DeletedProbeEvents != 40 || dryRep.DeletedSchedulerJobs != 1 {
		t.Fatalf("unexpected dryRun counts: %+v", dryRep)
	}

	rep, err := db.VacuumAndPruneTelemetry(ctx, 7, false)
	if err != nil {
		t.Fatalf("VacuumAndPruneTelemetry: %v", err)
	}
	if rep.DeletedProbeEvents != 40 || rep.DeletedSchedulerJobs != 1 {
		t.Fatalf("unexpected prune counts: %+v", rep)
	}
	if rep.ReclaimedBytes <= 0 {
		t.Fatalf("expected positive reclaimed bytes after VACUUM, got %+v", rep)
	}

	remProbes, err := db.ListProbeEvents(ctx, "", 10)
	if err != nil || len(remProbes) != 1 {
		t.Fatalf("expected 1 fresh probe event remaining, got %d (err=%v)", len(remProbes), err)
	}
	remJobs, err := db.ListSchedulerJobs(ctx, "", 10)
	if err != nil || len(remJobs) != 1 || remJobs[0].JobID != "job-old-running" {
		t.Fatalf("expected RUNNING job preserved, got %+v (err=%v)", remJobs, err)
	}
}

// gc keeps what "campaign audit" needs: one probe and one finished job per campaign, and every job that
// skipped its preflight, so that gc can neither break a good campaign nor hide a bad one.
func TestPruneTelemetryKeepsAuditReceipts(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "gc.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, camp := range []string{"a", "b"} {
		for i := range 3 {
			if _, err := db.RecordProbeEvent(ctx, ProbeEvent{CampaignID: camp, ProbeID: "host", Kind: "host", Status: "pass"}); err != nil {
				t.Fatal(err)
			}
			if err := db.UpsertSchedulerJob(ctx, SchedulerJob{JobID: camp + string(rune('0'+i)), CampaignID: camp, Kind: "gpu", State: "SUCCEEDED", PreflightStatus: "pass"}); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{JobID: "b-skip", CampaignID: "b", Kind: "gpu", State: "SUCCEEDED", PreflightStatus: "skipped"}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{JobID: "b-last", CampaignID: "b", Kind: "gpu", State: "SUCCEEDED", PreflightStatus: "pass"}); err != nil {
		t.Fatal(err)
	}
	dry, err := db.VacuumAndPruneTelemetry(ctx, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := db.VacuumAndPruneTelemetry(ctx, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if rep.DeletedProbeEvents != 4 || rep.DeletedSchedulerJobs != 5 || dry.DeletedProbeEvents != 4 || dry.DeletedSchedulerJobs != 5 {
		t.Fatalf("deleted %+v, dry run %+v; want 4 probes and 5 jobs", rep, dry)
	}
	for camp, want := range map[string]CampaignReceipts{
		"a": {Jobs: 1, ProbeEvents: 1},
		"b": {Jobs: 2, SkippedPreflight: 1, ProbeEvents: 1},
	} {
		if got, err := db.CountCampaignReceipts(ctx, camp); err != nil || got != want {
			t.Errorf("campaign %s keeps %+v, want %+v (err=%v)", camp, got, want, err)
		}
	}
}

func TestPruneTelemetryPreservesAllBudgetMeterSlots(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "gc-meters.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if err := db.CreateCampaign(ctx, Campaign{ID: "c-meter", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "c-meter",
		BaselineSHA256: strings.Repeat("a", 64),
		StartedAt:      "2026-12-20T00:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	for _, j := range []SchedulerJob{
		{JobID: "m-sweep", CampaignID: "c-meter", Kind: "gpu", Slot: SweepGPUMeterSlot, State: "SUCCEEDED", DurationMs: 1200, CreatedAt: "2026-12-20T00:00:01Z", UpdatedAt: "2026-12-20T00:00:02Z"},
		{JobID: "m-prof", CampaignID: "c-meter", Kind: "profile", Slot: ProfileGPUMeterSlot, State: "SUCCEEDED", DurationMs: 2300, CreatedAt: "2026-12-20T00:00:03Z", UpdatedAt: "2026-12-20T00:00:05Z"},
		{JobID: "m-lock", CampaignID: "c-meter", Kind: "gpu", Slot: GPULockWaitMeterSlot, State: "SUCCEEDED", PreflightStatus: LockWaitSpanPreflight, DurationMs: 3000, CreatedAt: "2026-12-20T00:00:06Z", UpdatedAt: "2026-12-20T00:00:09Z"},
		{JobID: "w-old", CampaignID: "c-meter", Kind: "gpu", Slot: "worker", State: "SUCCEEDED", PreflightStatus: "pass", DurationMs: 500, CreatedAt: "2026-12-20T00:00:10Z", UpdatedAt: "2026-12-20T00:00:11Z"},
		{JobID: "w-last", CampaignID: "c-meter", Kind: "gpu", Slot: "worker", State: "SUCCEEDED", PreflightStatus: "pass", DurationMs: 600, CreatedAt: "2026-12-20T00:00:12Z", UpdatedAt: "2026-12-20T00:00:13Z"},
	} {
		if err := db.UpsertSchedulerJob(ctx, j); err != nil {
			t.Fatal(err)
		}
	}
	before, err := db.GetCampaignUsage(ctx, "c-meter")
	if err != nil {
		t.Fatal(err)
	}
	if before.GPUMillis != 3500 || before.GPULockWaitMillis != 3000 {
		t.Fatalf("unexpected usage before gc: %+v", before)
	}
	dry, err := db.VacuumAndPruneTelemetry(ctx, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	if dry.DeletedSchedulerJobs != 1 {
		t.Fatalf("expected dry-run to select only w-old (1 row), got %+v", dry)
	}
	rep, err := db.VacuumAndPruneTelemetry(ctx, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if rep.DeletedSchedulerJobs != 1 {
		t.Fatalf("expected prune to delete only w-old (1 row), got %+v", rep)
	}
	after, err := db.GetCampaignUsage(ctx, "c-meter")
	if err != nil {
		t.Fatal(err)
	}
	if after.GPUMillis != before.GPUMillis || after.GPULockWaitMillis != before.GPULockWaitMillis {
		t.Fatalf("gc altered campaign usage: before=%+v after=%+v", before, after)
	}
}
