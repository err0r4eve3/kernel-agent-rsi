package datarsi

import (
	"context"
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLockWaitExcludedFromScoreWallAndConfirmExcludedFromAgentStall(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "mistral5x.sqlite")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// Campaign 1 reproduces neon-5x-gdn-wy + neon-5x-mxfp4-moe multi-agent single-GPU telemetry:
	// - Score s0002 ran 372s raw wall-clock, of which 290s was cross-campaign GPULockWaitMillis (net score = 82s < 90s heavy threshold).
	// - Confirm s0003 was created 560s after s0002 finished because campaign_finish waited on pre-finish pruning & shared GPU lock.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "neon-5x-lock-clean", Name: "neon-5x-lock-clean", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "neon-5x-lock-clean",
		ConfigJSON:     `{"arch_spec":{"name":"xcore1020"}}`,
		BaselineSHA256: "sha-root",
		StartedAt:      "2026-12-29T12:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	insertTimedSub := func(cid, id, purpose, sha, created, started, finished string, gpuMs, lockMs int64, resJSON string) string {
		t.Helper()
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			ID:           id,
			CampaignID:   cid,
			DedupKey:     id,
			Attempt:      1,
			Purpose:      purpose,
			ParentID:     "root",
			ParentSHA256: "sha-root",
			SourceSHA256: sha,
			SourceExt:    ".cu",
			CreatedAt:    created,
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:             store.SubmissionDone,
			GPUMillis:         gpuMs,
			GPULockWaitMillis: lockMs,
			ResultJSON:        resJSON,
		}); err != nil {
			t.Fatal(err)
		}
		if err := db.WithTx(ctx, func(conn *sql.Conn) error {
			_, e := conn.ExecContext(ctx,
				`UPDATE campaign_submissions SET created_at = ?, started_at = ?, finished_at = ? WHERE id = ?`,
				created, started, finished, sub.ID)
			return e
		}); err != nil {
			t.Fatal(err)
		}
		return sub.ID
	}

	// Historical persisted slow-failure artifact (242s raw wall, 236s GPU lock wait -> 6s net eval < 15s threshold).
	failSubID := insertTimedSub("neon-5x-lock-clean", "s0000", "quick", "sha-fail",
		"2026-12-29T12:00:00Z", "2026-12-29T12:00:00Z", "2026-12-29T12:04:02Z",
		5800, 236000, `{"verdict":"FAIL_CHECK","errors":["max_abs_err=0.5"]}`)
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID:  "neon-5x-lock-clean",
		Source:      store.FrictionEngine,
		Kind:        "wasted-effort",
		Signature:   "slow-failure:fail_check",
		Tool:        "campaign_submit",
		Text:        "FAIL_CHECK came only after 242 s of evaluation at stage check.",
		Submissions: []string{failSubID},
		Evidence:    failSubID + " quick FAIL_CHECK",
	}); err != nil {
		t.Fatal(err)
	}
	insertTimedSub("neon-5x-lock-clean", "s0001", "quick", "sha-a",
		"2026-12-29T12:04:10Z", "2026-12-29T12:04:10Z", "2026-12-29T12:04:30Z",
		15000, 5000, `{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":3.1}`)
	insertTimedSub("neon-5x-lock-clean", "s0002", "score", "sha-a",
		"2026-12-29T12:05:00Z", "2026-12-29T12:05:00Z", "2026-12-29T12:11:12Z", // 372s raw wall
		78000, 290000, // 290s lock wait -> 82s net score wall!
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":68.4,"geomean_speedup":3.16,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":31.6}]}`)
	insertTimedSub("neon-5x-lock-clean", "s0003", store.PurposeConfirm, "sha-a",
		"2026-12-29T12:20:32Z", "2026-12-29T12:20:32Z", "2026-12-29T12:21:10Z", // 560s pre-confirm gap
		35000, 3000,
		`{"verdict":"CONFIRMED","champion":"s0002","gain_vs_baseline_pct":68.5}`)

	// Campaign 2 has a genuine 420s mid-search agent stall between s1 and s2 (zero confirm involvement).
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "neon-5x-real-stall", Name: "neon-5x-real-stall", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "neon-5x-real-stall",
		ConfigJSON:     `{"arch_spec":{"name":"xcore1020"}}`,
		BaselineSHA256: "sha-root",
		StartedAt:      "2026-12-29T13:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	insertTimedSub("neon-5x-real-stall", "st-1", "quick", "sha-1",
		"2026-12-29T13:00:00Z", "2026-12-29T13:00:00Z", "2026-12-29T13:00:15Z",
		10000, 0, `{"verdict":"PASS_SLOWER","all_cases":true,"geomean_speedup":0.9}`)
	insertTimedSub("neon-5x-real-stall", "st-2", "quick", "sha-2",
		"2026-12-29T13:07:15Z", "2026-12-29T13:07:15Z", "2026-12-29T13:07:30Z", // 420s genuine agent gap
		10000, 0, `{"verdict":"PASS_FASTER","all_cases":true,"geomean_speedup":1.5}`)

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	byID := map[string]CampaignTrajectoryAudit{}
	for _, c := range suite.Campaigns {
		byID[c.CampaignID] = c
	}
	clean := byID["neon-5x-lock-clean"]
	if clean.Funnel.TotalLockWaitSeconds != 534.0 {
		t.Fatalf("expected TotalLockWaitSeconds=534.0, got %.1f", clean.Funnel.TotalLockWaitSeconds)
	}
	if clean.Funnel.MaxScoreWallSec != 82.0 {
		t.Fatalf("expected net MaxScoreWallSec=82.0 after lock-wait subtraction, got %.1f", clean.Funnel.MaxScoreWallSec)
	}
	if clean.Funnel.AgentStallAlert {
		t.Fatalf("confirm closure gap must not trigger AgentStallAlert: max_gap=%.1f (%s)", clean.Funnel.MaxAgentIdleGapSec, clean.Funnel.MaxAgentIdleBetween)
	}
	for _, act := range clean.Actions {
		if act.Category == "heavy-t2-score-cost" || act.Category == "agent-stall-gap" {
			t.Fatalf("unexpected false-positive audit action on lock-waited campaign: %+v", act)
		}
	}
	foundSlowFailure := false
	for _, fg := range suite.Frictions {
		if fg.Signature == "slow-failure:fail_check" {
			foundSlowFailure = true
			if fg.TraceVerified || fg.TraceMismatchCount != 1 {
				t.Fatalf("expected historical lock-waited slow-failure to have TraceVerified=false and TraceMismatchCount=1, got %+v", fg)
			}
		}
	}
	if !foundSlowFailure {
		t.Fatalf("expected slow-failure:fail_check friction group in audit suite")
	}

	stalled := byID["neon-5x-real-stall"]
	if !stalled.Funnel.AgentStallAlert || stalled.Funnel.MaxAgentIdleGapSec != 420.0 {
		t.Fatalf("genuine mid-campaign agent stall must still trigger alert, got alert=%v gap=%.1f", stalled.Funnel.AgentStallAlert, stalled.Funnel.MaxAgentIdleGapSec)
	}
}

func TestTopLevelJSONArrayHarvestAndVerifyCorpusIntegrity(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()
	scanRoot := filepath.Join(tmp, "scratch", "2026-12-29-n260-mistral-5x", "bench_results")
	datasetDir := filepath.Join(tmp, "dataset")
	if err := os.MkdirAll(scanRoot, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Raw llama-bench -o json top-level array (including a host model_filename that MUST NOT leak).
	hostModelPath := "/" + "Users/secretuser/models/nemochonk.gguf"
	llamaBenchArr := `[
  {"gpu_info":"MetaX N260","model_filename":"` + hostModelPath + `","n_prompt":2048,"n_gen":0,"n_depth":0,"avg_ts":1591.73},
  {"gpu_info":"MetaX N260","model_filename":"` + hostModelPath + `","n_prompt":0,"n_gen":64,"n_depth":0,"avg_ts":54.17}
]`
	if err := os.WriteFile(filepath.Join(scanRoot, "abba_v21_1_B_cand.json"), []byte(llamaBenchArr), 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. Top-level array of op_report entries.
	opReportArr := `[
  {"campaign_id":"neon-5x-arr-op1","operator":"dsa_mqa256","confirmation":"CONFIRMED","vs_ref":11.49,"gpu_s":569.4}
]`
	if err := os.WriteFile(filepath.Join(scanRoot, "op_report.json"), []byte(opReportArr), 0o644); err != nil {
		t.Fatal(err)
	}

	cat, err := HarvestCorpus(ctx, HarvestOptions{
		WorkspaceRoot: tmp,
		DatasetDir:    datasetDir,
		ScanRoots:     []string{scanRoot},
	})
	if err != nil {
		t.Fatalf("HarvestCorpus: %v", err)
	}
	if len(cat.UnparsedErrors) != 0 {
		t.Fatalf("expected 0 unparsed_errors on valid top-level JSON arrays, got %v", cat.UnparsedErrors)
	}
	if cat.PublicRuns < 2 {
		t.Fatalf("expected >=2 public runs ingested from top-level JSON arrays, got %d", cat.PublicRuns)
	}
	if err := VerifyCorpusIntegrity(datasetDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity failed on top-level JSON array harvest: %v", err)
	}

	// Verify host model_filename was stripped from public measurements.jsonl.
	measBytes, err := os.ReadFile(filepath.Join(datasetDir, "public", "measurements.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(measBytes), "secretuser") || strings.Contains(string(measBytes), "model_filename") {
		t.Fatalf("public measurements.jsonl leaked host model_filename: %s", string(measBytes))
	}

	// 3. Negative check: genuinely corrupted JSON MUST still fail VerifyCorpusIntegrity (no absence-as-pass).
	corruptScan := filepath.Join(tmp, "corrupt_scan")
	corruptDataset := filepath.Join(tmp, "corrupt_dataset")
	if err := os.MkdirAll(corruptScan, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(corruptScan, "abba_broken.json"), []byte(`[{"avg_ts": 100.0`), 0o644); err != nil {
		t.Fatal(err)
	}
	catBad, err := HarvestCorpus(ctx, HarvestOptions{
		WorkspaceRoot: tmp,
		DatasetDir:    corruptDataset,
		ScanRoots:     []string{corruptScan},
	})
	if err != nil {
		t.Fatalf("HarvestCorpus on corrupt fixture: %v", err)
	}
	if len(catBad.UnparsedErrors) == 0 {
		t.Fatalf("expected syntax-broken abba_broken.json to record an unparsed_error")
	}
	if err := VerifyCorpusIntegrity(corruptDataset); err == nil {
		t.Fatalf("expected VerifyCorpusIntegrity to reject non-empty unparsed_errors")
	}
}
