package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"strings"
	"testing"
)

func TestSchema12MigrationEmptySealRejectAndAuditTables(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "v11.db")

	// Seed a minimal v11-like database missing v12 columns.
	raw, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	_, err = raw.Exec(`
		CREATE TABLE campaigns (
			id TEXT PRIMARY KEY, name TEXT NOT NULL, protocol_id INTEGER, champion_node_id TEXT,
			state TEXT NOT NULL, close_reason TEXT, barren_rounds INTEGER NOT NULL DEFAULT 0,
			metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, closed_at TEXT
		) STRICT;
		CREATE TABLE campaign_contracts (
			campaign_id TEXT PRIMARY KEY, config_json TEXT NOT NULL DEFAULT '{}', baseline_sha256 TEXT NOT NULL,
			max_submissions INTEGER, max_gpu_ms INTEGER, max_wall_ms INTEGER, started_at TEXT NOT NULL
		) STRICT;
		CREATE TABLE campaign_submissions (
			id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, seq INTEGER NOT NULL, dedup_key TEXT NOT NULL,
			attempt INTEGER NOT NULL, purpose TEXT NOT NULL, parent_id TEXT NOT NULL DEFAULT '',
			parent_sha256 TEXT NOT NULL DEFAULT '', source_sha256 TEXT NOT NULL, source_ext TEXT NOT NULL DEFAULT '',
			family TEXT NOT NULL DEFAULT '', hypothesis TEXT NOT NULL DEFAULT '', evidence_refs_json TEXT NOT NULL DEFAULT '[]',
			cases_json TEXT NOT NULL DEFAULT '[]', state TEXT NOT NULL, worker_job TEXT NOT NULL DEFAULT '',
			retryable INTEGER NOT NULL DEFAULT 0, zero_gpu_t0 INTEGER NOT NULL DEFAULT 0, quota_exempt INTEGER NOT NULL DEFAULT 0,
			gpu_ms INTEGER NOT NULL DEFAULT 0, result_json TEXT NOT NULL DEFAULT '{}', reason TEXT NOT NULL DEFAULT '',
			created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT
		) STRICT;
		INSERT INTO campaigns (id, name, state, created_at) VALUES ('c11', 'c11', 'active', '2026-12-25T01:00:00Z');
		INSERT INTO campaign_contracts (campaign_id, baseline_sha256, started_at) VALUES ('c11', 'bsha', '2026-12-25T01:00:00Z');
		INSERT INTO campaign_submissions (id, campaign_id, seq, dedup_key, attempt, purpose, source_sha256, state, gpu_ms, reason, created_at)
		VALUES ('c11-s0001', 'c11', 1, 'dk1', 1, 'quick', 'ssha', 'infra', 99999, 'lock busy', '2026-12-25T01:00:01Z');
	`)
	_ = raw.Close()
	if err != nil {
		t.Fatalf("seed v11: %v", err)
	}

	db, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open migrate v11->v12: %v", err)
	}
	defer db.Close()

	// 1. Infra/void gpu_ms must NOT erode candidate GPU budget.
	u, err := db.GetCampaignUsage(ctx, "c11")
	if err != nil {
		t.Fatalf("GetCampaignUsage: %v", err)
	}
	if u.GPUMillis != 0 {
		t.Fatalf("expected infra submission gpu_ms=0 charged to budget, got %d", u.GPUMillis)
	}

	// 2. Empty sealed_manifests must fail closed instead of silently passing.
	mismatches, err := db.VerifySealedManifests(ctx, "c11", t.TempDir())
	if err == nil || len(mismatches) == 0 {
		t.Fatalf("expected VerifySealedManifests on empty table to fail closed, got err=%v mismatches=%v", err, mismatches)
	}

	// 3. campaign_sources mirror round-trip.
	if err := db.PutCampaignSource(ctx, CampaignSource{
		CampaignID: "c11", SHA256: "ssha", Ext: ".py", Role: "candidate", Content: "def k(): pass\n",
	}); err != nil {
		t.Fatalf("PutCampaignSource: %v", err)
	}
	src, ok, err := db.GetCampaignSource(ctx, "c11", "ssha")
	if err != nil || !ok || !strings.Contains(src.Content, "def k()") {
		t.Fatalf("GetCampaignSource: ok=%v src=%+v err=%v", ok, src, err)
	}
	allSrcs, err := db.ListCampaignSources(ctx, "c11")
	if err != nil || len(allSrcs) != 1 {
		t.Fatalf("ListCampaignSources: len=%d err=%v", len(allSrcs), err)
	}

	// 4. campaign_workspace_events round-trip.
	if _, err := db.RecordWorkspaceEvent(ctx, WorkspaceEvent{
		CampaignID: "c11", TargetPath: "kernel.py", PrevSHA256: "bad", RestoredParentID: "root", RestoredSHA256: "bsha",
	}); err != nil {
		t.Fatalf("RecordWorkspaceEvent: %v", err)
	}
	evs, err := db.ListWorkspaceEvents(ctx, "c11")
	if err != nil || len(evs) != 1 || evs[0].RestoredParentID != "root" {
		t.Fatalf("ListWorkspaceEvents: evs=%+v err=%v", evs, err)
	}

	// 5. Stale scheduler_jobs sweep.
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID: "job-hang", CampaignID: "c11", Kind: "gpu", State: "RUNNING",
	}); err != nil {
		t.Fatalf("UpsertSchedulerJob: %v", err)
	}
	closedCount, err := db.CloseStaleSchedulerJobs(ctx, "c11", "worker died")
	if err != nil || closedCount != 1 {
		t.Fatalf("CloseStaleSchedulerJobs: count=%d err=%v", closedCount, err)
	}
	jobs, _ := db.ListSchedulerJobs(ctx, "c11", 10)
	if len(jobs) != 1 || jobs[0].State != "FAILED" || !strings.Contains(jobs[0].ErrorText, "worker died") {
		t.Fatalf("expected FAILED scheduler job, got %+v", jobs)
	}
}
