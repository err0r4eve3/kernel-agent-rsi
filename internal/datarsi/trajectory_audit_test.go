package datarsi

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func seedAuditTestLedger(t *testing.T, dbPath string) {
	t.Helper()
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	defer db.Close()
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-audit", State: "active"}); err != nil {
		t.Fatalf("create campaign: %v", err)
	}
	maxSubs := int64(12)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-audit",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T01:00:00Z",
	}); err != nil {
		t.Fatalf("create contract: %v", err)
	}

	insertFinished := func(dedup, purpose, sha, created, started, finished string, zeroT0 bool, gpuMS int64, resultJSON string) {
		t.Helper()
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "camp-audit",
			DedupKey:     dedup,
			Purpose:      purpose,
			ParentID:     "root",
			ParentSHA256: strings.Repeat("a", 64),
			SourceSHA256: sha,
			SourceExt:    ".py",
			Family:       "vec-load",
			Hypothesis:   "test",
		})
		if err != nil {
			t.Fatalf("reserve %s: %v", dedup, err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, "camp-audit", "w1"); err != nil {
			t.Fatalf("claim %s: %v", dedup, err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ZeroGPUT0:  zeroT0,
			GPUMillis:  gpuMS,
			ResultJSON: resultJSON,
		}); err != nil {
			t.Fatalf("finish %s: %v", dedup, err)
		}
		err = db.WithTx(ctx, func(conn *sql.Conn) error {
			_, e := conn.ExecContext(ctx, `UPDATE campaign_submissions SET created_at=?, started_at=?, finished_at=? WHERE id=?`,
				created, started, finished, sub.ID)
			return e
		})
		if err != nil {
			t.Fatalf("set timestamps %s: %v", dedup, err)
		}
	}

	// s0001: KP15 type-annotation false positive
	insertFinished("d1", "quick", strings.Repeat("1", 64),
		"2026-12-24T01:00:05Z", "2026-12-24T01:00:05Z", "2026-12-24T01:00:06Z", true, 0,
		`{"error_stage":"lint","lint_result":{"lint_passed":false,"errors":[{"rule_id":"KP15","message":"monkeypatch","excerpt":"BLOCK_L: tl.constexpr = N_VEC * 8"}]}}`)

	// s0002 + s0003: quick passes gate, same hash fails score with INCORRECT_ORACLE, plus >180s agent stall before s0004
	insertFinished("d2", "quick", strings.Repeat("2", 64),
		"2026-12-24T01:00:10Z", "2026-12-24T01:00:10Z", "2026-12-24T01:00:14Z", false, 3500,
		`{"gate":{"all_correct":true,"cases_passed":2,"cases_total":2}}`)
	insertFinished("d3", "score", strings.Repeat("2", 64),
		"2026-12-24T01:00:20Z", "2026-12-24T01:00:20Z", "2026-12-24T01:00:24Z", false, 3200,
		`{"verdict":"INCORRECT_ORACLE","stage":"T1","diagnostic":"quantile: p99=0.0104 > 0.0100"}`)

	// s0004: specialist faster on case 1 (20 us vs 50 us), slower on case 2 (90 us vs 40 us) after 400s agent stall
	insertFinished("d4", "score", strings.Repeat("4", 64),
		"2026-12-24T01:07:05Z", "2026-12-24T01:07:05Z", "2026-12-24T01:07:20Z", false, 14000,
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":45.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":20},{"case":2,"verdict":"GAIN","baseline_us":100,"candidate_us":90}]}`)

	// s0005: final champion faster overall (50 us, 25 us) -> lags s0004 on case 1, leaving synthesis headroom
	insertFinished("d5", "score", strings.Repeat("5", 64),
		"2026-12-24T01:07:30Z", "2026-12-24T01:07:30Z", "2026-12-24T01:09:40Z", false, 125000,
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":64.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":50},{"case":2,"verdict":"GAIN","baseline_us":100,"candidate_us":25}]}`)

	// s0006: confirm fails with both case=1 attribution bias and near-tie flip across 2 candidates
	insertFinished("d6", store.PurposeConfirm, strings.Repeat("5", 64),
		"2026-12-24T01:09:45Z", "2026-12-24T01:09:45Z", "2026-12-24T01:09:55Z", false, 9000,
		`{"verdict":"NOT_CONFIRMED","retested":[{"id":"camp-audit-s0005","confirmed":false,"reason":"T1 correctness failed on case=1 (near-tie top-k index flip: 2/64296 integer elements mismatch)"},{"id":"camp-audit-s0004","confirmed":false,"reason":"T1 correctness failed on case=1"}]}`)
}

func TestAuditLedgerPathsDetectsAllHistoricalPatternsReadOnly(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "campaigns.db")
	seedAuditTestLedger(t, dbPath)

	rawBefore, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	shaBefore := sha256.Sum256(rawBefore)

	suite, err := AuditLedgerPaths(context.Background(), []string{tmp}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths failed: %v", err)
	}

	rawAfter, err := os.ReadFile(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if sha256.Sum256(rawAfter) != shaBefore {
		t.Fatalf("read-only audit mutated SQLite file bytes")
	}

	if suite.Summary.TotalCampaigns != 1 || len(suite.Campaigns) != 1 {
		t.Fatalf("expected 1 audited campaign, got %+v", suite.Summary)
	}
	c := suite.Campaigns[0]
	if len(c.T0Signals) != 1 || c.T0Signals[0].RuleID != "KP15" || !c.T0Signals[0].SuspectFalsePositive {
		t.Fatalf("expected KP15 suspect false positive, got %+v", c.T0Signals)
	}
	if len(c.GateGaps) != 1 || c.GateGaps[0].ScoreVerdict != "INCORRECT_ORACLE" {
		t.Fatalf("expected 1 quick->score gate gap, got %+v", c.GateGaps)
	}
	if c.Funnel.MaxAgentIdleGapSec < 400 {
		t.Fatalf("expected >=400s agent stall detection, got %.1fs", c.Funnel.MaxAgentIdleGapSec)
	}
	if c.Shapes.SynthesisHeadroomPct <= 50 || len(c.Shapes.LaggingVsArchive) != 1 {
		t.Fatalf("expected strong bucket synthesis headroom on case 1, got %+v", c.Shapes)
	}
	if !c.Confirm.FirstCaseAttributionBias || !c.Confirm.NearTieSeedFlip {
		t.Fatalf("expected confirm case=1 bias + near-tie flip diagnostics, got %+v", c.Confirm)
	}
	md := RenderTrajectoryAuditMarkdown(suite)
	for _, token := range []string{"camp-audit", "t0-false-positive", "quick-score-gate-gap", "agent-stall-gap", "per-shape-regression-or-synthesis"} {
		if !strings.Contains(md, token) {
			t.Fatalf("expected markdown output to contain %q:\n%s", token, md)
		}
	}
}
