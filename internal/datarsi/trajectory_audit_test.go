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

func TestAuditSingleCaseUnacceptedCampaignSkipsFalseChampionAndSynthesis(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "single_case.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-1case", State: "active"}); err != nil {
		t.Fatalf("create campaign: %v", err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-1case",
		BaselineSHA256: strings.Repeat("b", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-24T02:00:00Z",
	}); err != nil {
		t.Fatalf("create contract: %v", err)
	}
	addScore := func(dedup, sha, created, started, finished string, gpuMS int64, res string) {
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "camp-1case",
			DedupKey:     dedup,
			Purpose:      "score",
			ParentID:     "root",
			ParentSHA256: strings.Repeat("b", 64),
			SourceSHA256: sha,
			SourceExt:    ".cu",
			Family:       "cta-swizzle",
			Hypothesis:   "single case",
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, _, cerr := db.ClaimNextSubmission(ctx, "camp-1case", "w1"); cerr != nil {
			t.Fatal(cerr)
		}
		if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			GPUMillis:  gpuMS,
			ResultJSON: res,
		}); ferr != nil {
			t.Fatal(ferr)
		}
		if uerr := db.WithTx(ctx, func(conn *sql.Conn) error {
			_, e := conn.ExecContext(ctx, `UPDATE campaign_submissions SET created_at=?, started_at=?, finished_at=? WHERE id=?`,
				created, started, finished, sub.ID)
			return e
		}); uerr != nil {
			t.Fatal(uerr)
		}
	}
	// Two rejected 1-case score submissions with 300s host compile+eval wall time vs 20s GPU time.
	addScore("s1", strings.Repeat("c", 64),
		"2026-12-24T02:00:00Z", "2026-12-24T02:00:00Z", "2026-12-24T02:05:00Z", 20000,
		`{"verdict":"NOISY","accepted":false,"gain_vs_baseline_pct":1.2,"cases":[{"case":2,"verdict":"NOISY","baseline_us":1520,"candidate_us":1502}]}`)
	addScore("s2", strings.Repeat("d", 64),
		"2026-12-24T02:05:10Z", "2026-12-24T02:05:10Z", "2026-12-24T02:10:10Z", 20000,
		`{"verdict":"REGRESSION","accepted":false,"gain_vs_baseline_pct":-4.5,"cases":[{"case":2,"verdict":"REGRESSION","baseline_us":1520,"candidate_us":1588}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	if len(suite.Campaigns) != 1 {
		t.Fatalf("expected 1 campaign, got %d", len(suite.Campaigns))
	}
	c := suite.Campaigns[0]
	if c.Shapes.ChampionSubmissionID != "" {
		t.Fatalf("expected empty ChampionSubmissionID when zero score submissions accepted, got %q", c.Shapes.ChampionSubmissionID)
	}
	if c.Shapes.TotalCases != 1 || c.Shapes.SynthesisHeadroomPct != 0 {
		t.Fatalf("expected 1 case with 0 synthesis headroom, got %+v", c.Shapes)
	}
	if c.Funnel.EvalSlotOccupancyPct <= c.Funnel.GPUUtilizationPct || c.Funnel.EvalSlotOccupancyPct < 90 {
		t.Fatalf("expected high EvalSlotOccupancyPct (>90%%) vs low GPUUtilizationPct, got slot=%.1f%% gpu=%.1f%%",
			c.Funnel.EvalSlotOccupancyPct, c.Funnel.GPUUtilizationPct)
	}
	for _, act := range c.Actions {
		if act.Category == "per-shape-regression-or-synthesis" {
			t.Fatalf("single-case unaccepted campaign must not recommend per-shape-regression-or-synthesis: %+v", act)
		}
	}
	foundHeavy := false
	for _, act := range c.Actions {
		if act.Category == "heavy-t2-score-cost" && strings.Contains(act.Summary, "eval-slot occupancy") {
			foundHeavy = true
		}
	}
	if !foundHeavy {
		t.Fatalf("expected heavy-t2-score-cost action reporting eval-slot occupancy, got %+v", c.Actions)
	}
}

func TestAuditAlreadySynthesizedChampionSkipsFalseSynthesisAction(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "synth.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("open db: %v", err)
	}
	ctx := context.Background()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-synth", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(8)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-synth",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-25T07:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	add := func(dedup, fam, sha, res string) {
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: "camp-synth", DedupKey: dedup, Purpose: "score", ParentID: "root",
			ParentSHA256: strings.Repeat("a", 64), SourceSHA256: sha, SourceExt: ".py", Family: fam,
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, _, cerr := db.ClaimNextSubmission(ctx, "camp-synth", "w1"); cerr != nil {
			t.Fatal(cerr)
		}
		if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, GPUMillis: 3500, ResultJSON: res,
		}); ferr != nil {
			t.Fatal(ferr)
		}
	}
	add("s1", "fusion", strings.Repeat("1", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":98.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":320,"candidate_us":30},{"case":2,"verdict":"GAIN","baseline_us":8000,"candidate_us":100}]}`)
	add("s2", "bucket_router_synthesis", strings.Repeat("2", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":98.1,"cases":[{"case":1,"verdict":"GAIN","baseline_us":320,"candidate_us":27},{"case":2,"verdict":"GAIN","baseline_us":8000,"candidate_us":117}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	c := suite.Campaigns[0]
	if c.Shapes.SynthesisHeadroomPct <= 0 {
		t.Fatalf("expected true synthesis_headroom_pct preserved in metrics, got %+v", c.Shapes)
	}
	for _, act := range c.Actions {
		if act.Category == "per-shape-regression-or-synthesis" {
			t.Fatalf("already-synthesized champion with 0 regressions must not emit false synthesis action: %+v", act)
		}
	}
}

func TestAuditCampaignTrajectoryCounterfactualMetrics(t *testing.T) {
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "cf.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-cf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	maxSubs := int64(10)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-cf",
		BaselineSHA256: strings.Repeat("a", 64),
		MaxSubmissions: &maxSubs,
		StartedAt:      "2026-12-26T07:00:00Z",
	}); err != nil {
		t.Fatal(err)
	}
	add := func(dedup, purpose, sha, res string) {
		sub, _, rerr := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: "camp-cf", DedupKey: dedup, Purpose: purpose, ParentID: "root",
			ParentSHA256: strings.Repeat("a", 64), SourceSHA256: sha, SourceExt: ".py", Family: "fusion",
		})
		if rerr != nil {
			t.Fatal(rerr)
		}
		if _, _, cerr := db.ClaimNextSubmission(ctx, "camp-cf", "w1"); cerr != nil {
			t.Fatal(cerr)
		}
		if _, ferr := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State: store.SubmissionDone, GPUMillis: 1200, ResultJSON: res,
		}); ferr != nil {
			t.Fatal(ferr)
		}
	}
	add("s1", "score", strings.Repeat("1", 64),
		`{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":50.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":60},{"case":2,"verdict":"GAIN","baseline_us":200,"candidate_us":80}],"buckets":[{"bucket":"B0_TINY","speedup_vs_parent":0.95},{"bucket":"B1_LARGE","speedup_vs_parent":1.40}]}`)
	add("s2", "score", strings.Repeat("2", 64),
		`{"verdict":"REGRESSION_VS_PARENT","accepted":false,"gain_vs_baseline_pct":40.0,"cases":[{"case":1,"verdict":"GAIN","baseline_us":100,"candidate_us":50},{"case":2,"verdict":"GAIN","baseline_us":200,"candidate_us":120}],"buckets":[{"bucket":"B0_TINY","speedup_vs_parent":1.10},{"bucket":"B1_LARGE","speedup_vs_parent":0.90}]}`)
	add("c1", store.PurposeConfirm, strings.Repeat("1", 64),
		`{"verdict":"NOT_CONFIRMED","in_loop_gain_pct":75.0,"retested":[{"id":"s1","confirmed":false,"reason":"fresh seed mismatch"}]}`)
	_ = db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{dbPath}, "")
	if err != nil {
		t.Fatalf("AuditLedgerPaths: %v", err)
	}
	c := suite.Campaigns[0]
	if c.Shapes.SynthesisHeadroomNats <= 0 {
		t.Fatalf("expected positive synthesis_headroom_nats, got %+v", c.Shapes)
	}
	if c.Confirm.ConfirmFallbackLossNats <= 1.0 {
		t.Fatalf("expected confirm_fallback_loss_nats ~= ln(4) ~ 1.386, got %+v", c.Confirm)
	}
	if c.Funnel.CounterfactualB0StopSavedPct != 25 || c.Funnel.CounterfactualB0StopKilledGain != 1 {
		t.Fatalf("expected B0 stop saved=25%% killed=1, got %+v", c.Funnel)
	}
	md := RenderTrajectoryAuditMarkdown(suite)
	if !strings.Contains(md, "B0<0.97x Stop (Saved/Killed)") || !strings.Contains(md, "Confirm (Loss nats)") {
		t.Fatalf("rendered markdown missing counterfactual columns:\n%s", md)
	}
}
