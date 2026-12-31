package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
)

func TestReadOnlyLegacyV5AndV6Ledgers(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	const seedInsert = `INSERT INTO campaign_submissions (id, campaign_id, seq, dedup_key, attempt, purpose, parent_id, parent_sha256,
		source_sha256, source_ext, family, hypothesis, cases_json, state, worker_job, retryable, gpu_ms, result_json, reason, created_at, started_at, finished_at)
		VALUES ('c1-s0001', 'c1', 1, 'dk1', 1, 'quick', 'root', 'p0', 'sha1', '.py', 'fusion', 'h', '[1]', 'done', '', 0, 1200, '{"verdict":"PASS_FASTER"}', '', '2026-12-24T01:00:01Z', '2026-12-24T01:00:01Z', '2026-12-24T01:00:02Z'),
		       ('c1-s0002', 'c1', 2, 'dk2', 1, 'score', 'root', 'p0', 'sha1', '.py', 'fusion', 'h', '[]', 'done', '', 0, 3400, '{"verdict":"GAIN"}', '', '2026-12-24T01:00:03Z', '2026-12-24T01:00:03Z', '2026-12-24T01:00:06Z');`
	for _, tc := range []struct {
		name     string
		extraDDL string
	}{
		{name: "v5_no_zero_gpu_no_quota_exempt"},
		{name: "v6_zero_gpu_only_no_quota_exempt", extraDDL: "zero_gpu_t0 INTEGER NOT NULL DEFAULT 0,"},
		{name: "v7_to_v9_zero_gpu_and_quota_exempt_no_evidence_refs", extraDDL: "zero_gpu_t0 INTEGER NOT NULL DEFAULT 0, quota_exempt INTEGER NOT NULL DEFAULT 0,"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dbPath := filepath.Join(t.TempDir(), "legacy.db")
			raw, err := sql.Open("sqlite", dbPath)
			if err != nil {
				t.Fatal(err)
			}
			ddl := `
				CREATE TABLE campaigns (
					id TEXT PRIMARY KEY,
					name TEXT NOT NULL,
					operator_name TEXT NOT NULL,
					hardware_id TEXT NOT NULL DEFAULT '',
					state TEXT NOT NULL DEFAULT 'closed',
					champion_id TEXT,
					current_round INTEGER NOT NULL DEFAULT 0,
					close_reason TEXT,
					created_at TEXT NOT NULL,
					updated_at TEXT NOT NULL
				);
				CREATE TABLE campaign_contracts (
					campaign_id TEXT PRIMARY KEY,
					config_json TEXT NOT NULL,
					baseline_sha256 TEXT NOT NULL,
					max_submissions INTEGER,
					max_gpu_ms INTEGER,
					max_wall_ms INTEGER,
					started_at TEXT NOT NULL
				);
				CREATE TABLE campaign_submissions (
					id TEXT PRIMARY KEY,
					campaign_id TEXT NOT NULL,
					seq INTEGER NOT NULL,
					dedup_key TEXT NOT NULL,
					attempt INTEGER NOT NULL DEFAULT 1,
					purpose TEXT NOT NULL,
					parent_id TEXT NOT NULL,
					parent_sha256 TEXT NOT NULL,
					source_sha256 TEXT NOT NULL,
					source_ext TEXT NOT NULL DEFAULT '',
					family TEXT NOT NULL DEFAULT '',
					hypothesis TEXT NOT NULL DEFAULT '',
					cases_json TEXT NOT NULL DEFAULT '[]',
					state TEXT NOT NULL,
					worker_job TEXT NOT NULL DEFAULT '',
					retryable INTEGER NOT NULL DEFAULT 0,
					` + tc.extraDDL + `
					gpu_ms INTEGER NOT NULL DEFAULT 0,
					result_json TEXT NOT NULL DEFAULT '{}',
					reason TEXT NOT NULL DEFAULT '',
					created_at TEXT NOT NULL,
					started_at TEXT,
					finished_at TEXT
				);
				INSERT INTO campaigns (id, name, operator_name, state, created_at, updated_at)
				VALUES ('c1', 'c1', 'op', 'closed', '2026-12-24T01:00:00Z', '2026-12-24T01:00:10Z');
				INSERT INTO campaign_contracts (campaign_id, config_json, baseline_sha256, max_submissions, started_at)
				VALUES ('c1', '{}', 'base0', 6, '2026-12-24T01:00:00Z');
			` + seedInsert
			if _, err := raw.Exec(ddl); err != nil {
				raw.Close()
				t.Fatalf("seed legacy schema: %v", err)
			}
			raw.Close()

			ro, err := OpenReadOnly(dbPath)
			if err != nil {
				t.Fatalf("OpenReadOnly: %v", err)
			}
			defer ro.Close()

			subs, err := ro.ListSubmissions(ctx, "c1", "")
			if err != nil {
				t.Fatalf("ListSubmissions: %v", err)
			}
			if len(subs) != 2 {
				t.Fatalf("got %d submissions, want 2", len(subs))
			}
			s1, err := ro.GetSubmission(ctx, "c1-s0001")
			if err != nil || s1.Purpose != "quick" {
				t.Fatalf("GetSubmission: s=%+v err=%v", s1, err)
			}
			usage, err := ro.GetCampaignUsage(ctx, "c1")
			if err != nil {
				t.Fatalf("GetCampaignUsage: %v", err)
			}
			if usage.Submissions != 1 || usage.FreeScorePromotions != 1 || usage.GPUMillis != 4600 {
				t.Fatalf("unexpected usage on legacy db: %+v", usage)
			}
		})
	}
}

// A ledger from before the scheduler and probe tables still gives a trace of its submissions.
func TestTraceOfALedgerWithoutSchedulerTables(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "old.db")
	db, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, Campaign{ID: "c1"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`DROP TABLE scheduler_jobs; DROP TABLE probe_events; PRAGMA user_version = 5;`); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	ro, err := OpenReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	defer ro.Close()
	b, err := ro.BuildCampaignTrace(ctx, "c1")
	if err != nil || b.Summary.TotalSpans != 1 {
		t.Fatalf("want the campaign span alone, got %+v (err %v)", b.Summary, err)
	}
	if ok, err := ro.HasProbeSummary(ctx, "c1", "prof-"); ok || err != nil {
		t.Fatalf("usable probe = %v, err %v", ok, err)
	}
}
