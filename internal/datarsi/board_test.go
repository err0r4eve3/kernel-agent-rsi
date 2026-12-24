package datarsi

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestBoardRenderAlignmentAndRollup(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	ctx := context.Background()

	// Campaign 1: CONFIRMED winner with 2x speedup.
	if err := db.EnsureCampaign(ctx, "silu-r2", "silu"); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(6)
	maxWall := int64(300000)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "silu-r2",
		BaselineSHA256: "base0001",
		MaxSubmissions: &maxSubs,
		MaxWallMillis:  &maxWall,
	}); err != nil {
		t.Fatal(err)
	}
	mustSub := func(s store.Submission, out store.SubmissionOutcome) {
		t.Helper()
		res, _, err := db.ReserveSubmission(ctx, s)
		if err != nil {
			t.Fatalf("ReserveSubmission(%s): %v", s.ID, err)
		}
		if _, ok, err := db.ClaimNextSubmission(ctx, s.CampaignID, "job-1"); err != nil || !ok {
			t.Fatalf("ClaimNextSubmission(%s): ok=%v err=%v", s.ID, ok, err)
		}
		if _, err := db.FinishSubmission(ctx, res.ID, out); err != nil {
			t.Fatalf("FinishSubmission(%s): %v", s.ID, err)
		}
	}

	mustSub(store.Submission{
		ID: "silu-s1", CampaignID: "silu-r2", DedupKey: "k1", Purpose: "quick", SourceSHA256: "sha1",
	}, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ZeroGPUT0:  true,
		ResultJSON: `{"error_stage":"lint","lint_result":{"errors":[{"rule_id":"KP21","message":"unlaunched"}]}}`,
	})
	mustSub(store.Submission{
		ID: "silu-s2", CampaignID: "silu-r2", DedupKey: "k2", Purpose: "quick", SourceSHA256: "sha2",
	}, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  4200,
		ResultJSON: `{"all_cases":true,"buckets":[{"bucket":"B0","speedup_vs_root":1.85}]}`,
	})
	mustSub(store.Submission{
		ID: "silu-s3", CampaignID: "silu-r2", DedupKey: "k3", Purpose: "score", SourceSHA256: "sha2",
	}, store.SubmissionOutcome{
		State:     store.SubmissionDone,
		GPUMillis: 15800,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"geomean_speedup":2.000,"gain_vs_baseline_pct":50.0,"gpu_event_us":120.4,"n_regs":64,"n_spills":0,"cases":[` +
			`{"case":1,"verdict":"GAIN","baseline_us":200,"candidate_us":100},` +
			`{"case":2,"verdict":"GAIN","baseline_us":400,"candidate_us":200}]}`,
	})
	mustSub(store.Submission{
		ID: "silu-s4", CampaignID: "silu-r2", DedupKey: "k4", Purpose: store.PurposeConfirm, SourceSHA256: "sha2",
	}, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  16000,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"silu-s3","gain_vs_baseline_pct":50.0,"in_loop_gain_pct":50.0}`,
	})
	_, _ = db.Raw().Exec(`UPDATE campaigns SET state = 'closed' WHERE id = 'silu-r2'`)

	// Campaign 2: NOT_CONFIRMED 1-ULP near-tie flip.
	if err := db.EnsureCampaign(ctx, "moe-r2", "moe"); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "moe-r2",
		BaselineSHA256: "base0002",
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T03:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	mustSub(store.Submission{
		ID: "moe-s1", CampaignID: "moe-r2", DedupKey: "m1", Purpose: "score", SourceSHA256: "msha1",
	}, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  9000,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"geomean_speedup":1.500,"gain_vs_baseline_pct":33.333,"cases":[{"case":1,"verdict":"GAIN","baseline_us":150,"candidate_us":100}]}`,
	})
	mustSub(store.Submission{
		ID: "moe-s2", CampaignID: "moe-r2", DedupKey: "m2", Purpose: store.PurposeConfirm, SourceSHA256: "msha1",
	}, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  9500,
		ResultJSON: `{"verdict":"NOT_CONFIRMED","retested":[{"id":"moe-s1","confirmed":false,"reason":"case9: 2/64296 integer elements mismatch (1-ULP near-tie)"}]}`,
	})
	_, _ = db.Raw().Exec(`UPDATE campaigns SET state = 'closed' WHERE id = 'moe-r2'`)
	_ = db.Close()

	suite, err := LoadBoardSuite(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("LoadBoardSuite: %v", err)
	}
	if suite.Rollup.TotalCampaigns != 2 || suite.Rollup.ConfirmedCampaigns != 1 || suite.Rollup.FlipCampaigns != 1 {
		t.Fatalf("unexpected rollup: %+v", suite.Rollup)
	}
	// Confirmed geomean = sqrt(2.0 * 1.0) = 1.414; In-loop geomean = sqrt(2.0 * 1.5) = 1.732
	if suite.Rollup.ConfirmedGeomean < 1.41 || suite.Rollup.ConfirmedGeomean > 1.42 {
		t.Fatalf("expected confirmed geomean ~1.414, got %.3f", suite.Rollup.ConfirmedGeomean)
	}
	if suite.Rollup.InLoopGeomean < 1.73 || suite.Rollup.InLoopGeomean > 1.74 {
		t.Fatalf("expected in-loop geomean ~1.732, got %.3f", suite.Rollup.InLoopGeomean)
	}

	for _, color := range []bool{false, true} {
		tui := RenderBoardTUI(suite, BoardRenderOptions{Width: 108, Color: color, MaxDetail: 2})
		for i, line := range strings.Split(strings.TrimSuffix(tui, "\n"), "\n") {
			if vw := visWidth(line); vw != 108 {
				t.Fatalf("color=%v line %d visual width = %d, want 108:\n%s", color, i+1, vw, line)
			}
		}
		for _, want := range []string{"KARSI TOP", "silu-r2", "moe-r2", "[OK  ]", "[FLIP]", "T0:KP21", "1-ULP"} {
			if !strings.Contains(tui, want) {
				t.Fatalf("color=%v TUI missing %q:\n%s", color, want, tui)
			}
		}
	}

	tbl := RenderBoardTable(suite, BoardRenderOptions{Width: 108, Color: false})
	for _, want := range []string{"CAMPAIGN", "silu-r2", "2.000x", "FLIP"} {
		if !strings.Contains(tbl, want) {
			t.Fatalf("table missing %q:\n%s", want, tbl)
		}
	}

	// Substring filter works cleanly.
	filtered, err := LoadBoardSuite(ctx, []string{dbPath}, "moe")
	if err != nil || len(filtered.Campaigns) != 1 || filtered.Campaigns[0].CampaignID != "moe-r2" {
		t.Fatalf("filter 'moe' failed: %+v err=%v", filtered.Campaigns, err)
	}
}
