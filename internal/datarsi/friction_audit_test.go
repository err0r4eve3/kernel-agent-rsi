package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestAuditEscalatesFrictionsThatRecurAcrossCampaigns(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	p := filepath.Join(dir, "campaigns.db")
	db, err := store.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	rec := func(f store.Friction) store.Friction {
		t.Helper()
		out, _, err := db.RecordFriction(ctx, f)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	slow := store.Friction{CampaignID: "c1", Source: store.FrictionEngine, Kind: "wasted-effort", Signature: "slow-failure:incorrect", Text: "INCORRECT after 16 s", Submissions: []string{"c1-s0001"}}
	seen := rec(slow)
	rec(store.Friction{CampaignID: "c1", Source: store.FrictionAgent, Kind: "wasted-effort", Signature: "a", Text: "weights load before the import check", Evidence: "eval.py:12", AboutID: seen.ID})
	slow.CampaignID, slow.Submissions = "c2", []string{"c2-s0003"}
	rec(slow)
	rec(store.Friction{CampaignID: "c1", Source: store.FrictionEngine, Kind: "tool-failure", Signature: "noisy-timing", Text: "once only"})
	fixed := store.Friction{CampaignID: "c1", Source: store.FrictionEngine, Kind: "tool-failure", Signature: "infra:x", Text: "fixed"}
	for _, c := range []string{"c1", "c2"} {
		fixed.CampaignID = c
		if _, err := db.ResolveFriction(ctx, rec(fixed).ID, "TestFix"); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{p}, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(suite.Frictions) != 4 || suite.Summary.RecurringFrictions != 1 || suite.Summary.OpenFrictions != 3 {
		t.Fatalf("summary %+v, frictions %+v", suite.Summary, suite.Frictions)
	}
	for _, g := range suite.Frictions {
		if (g.Escalation != nil) != (g.Signature == slow.Signature) {
			t.Errorf("%s: escalation %+v", g.Signature, g.Escalation)
		}
		if g.Signature == slow.Signature {
			if err := rsi.ValidateBehavioralRubric(*g.Rubric); err != nil || !strings.Contains(g.Escalation.Summary, "regression fixture") {
				t.Errorf("rubric %v, escalation %+v", err, g.Escalation)
			}
			if len(g.Causes) != 1 || !strings.Contains(g.Causes[0], "eval.py:12") {
				t.Errorf("causes %v", g.Causes)
			}
		}
	}
	if md := RenderTrajectoryAuditMarkdown(suite); !strings.Contains(md, "Workflow Frictions") || !strings.Contains(md, "weights load") {
		t.Errorf("markdown lacks frictions:\n%s", md)
	}
}

func TestEveryFrictionClassHasAValidRubric(t *testing.T) {
	t.Parallel()
	for _, src := range []string{store.FrictionEngine, store.FrictionAgent} {
		for _, sig := range []string{"slow-failure:x", "noisy-timing", "t0-repeat", "quick-score-flip", "stuck-loop:abab-oscillation", "infra:x", "tool:campaign_submit:x"} {
			if err := rsi.ValidateBehavioralRubric(frictionRubric(&FrictionGroup{Source: src, Signature: sig}, []string{"s1"})); err != nil {
				t.Errorf("%s %s: %v", src, sig, err)
			}
		}
	}
}

func TestAuditTraceVerificationAltitudeAndEfficiencyGate(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	p := filepath.Join(t.TempDir(), "campaigns.db")
	seedAuditTestLedger(t, p) // seeds campaign "camp-audit" with real finished submissions
	db, err := store.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	realSubs, err := db.ListSubmissions(ctx, "camp-audit", "")
	if err != nil || len(realSubs) == 0 {
		t.Fatalf("ListSubmissions(camp-audit): err=%v len=%d", err, len(realSubs))
	}
	realFinishedID := ""
	for _, s := range realSubs {
		if s.State == store.SubmissionDone {
			realFinishedID = s.ID
			break
		}
	}
	if realFinishedID == "" {
		t.Fatalf("expected at least one finished submission in camp-audit")
	}
	// Create a second campaign with one non-terminal submission and one cross-campaign citation to camp-audit's real submission.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-audit-2"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "camp-audit-2", BaselineSHA256: "base"}); err != nil {
		t.Fatal(err)
	}
	// Reserve a non-terminal (queued) submission and verify citing a non-terminal submission also fails trace check.
	if _, _, err := db.ReserveSubmission(ctx, store.Submission{ID: "camp-audit-2-s0001", CampaignID: "camp-audit-2", DedupKey: "dk1", SourceSHA256: "sha1", Purpose: "quick"}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID: "camp-audit-2", Source: store.FrictionAgent, Kind: "tool-failure",
		Signature: "tool-failure:non-terminal", Text: "claimed failure on queued sub",
		Evidence: "wrong state", Submissions: []string{"camp-audit-2-s0001"},
	}); err != nil {
		t.Fatal(err)
	}
	// Cross-campaign citation of a real finished submission from camp-audit inside camp-audit-2 must fail trace check.
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID: "camp-audit-2", Source: store.FrictionAgent, Kind: "tool-failure",
		Signature: "tool-failure:cross-campaign-real", Text: "cited real sub from another campaign",
		Evidence: "cross-campaign trace", Submissions: []string{realFinishedID},
	}); err != nil {
		t.Fatal(err)
	}
	// Oodle-style hallucinated submission IDs ("fabricated-sub") in both real campaigns -> must fail trace verification, keep Hits=0, and NOT escalate.
	for _, cid := range []string{"camp-audit", "camp-audit-2"} {
		if _, _, err := db.RecordFriction(ctx, store.Friction{
			CampaignID: cid, Source: store.FrictionAgent, Kind: "tool-failure",
			Signature: "tool-failure:hallucinated", Text: "6h query returned 0 rows",
			Evidence: "wrong trace", Submissions: []string{"fabricated-sub"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	suite, err := AuditLedgerPaths(ctx, []string{p}, "")
	if err != nil {
		t.Fatal(err)
	}
	foundHallucinated, foundNonTerminal, foundCrossCampaign := false, false, false
	for _, g := range suite.Frictions {
		switch g.Signature {
		case "tool-failure:hallucinated":
			foundHallucinated = true
			if g.TraceVerified || g.TraceMismatchCount != 2 || g.Hits != 0 || g.Open || g.Escalation != nil {
				t.Fatalf("expected fabricated trace to be rejected with Hits=0 and no escalation, got %+v", g)
			}
			if g.TargetAltitude != "tool_code" {
				t.Errorf("TargetAltitude = %q, want tool_code", g.TargetAltitude)
			}
		case "tool-failure:non-terminal":
			foundNonTerminal = true
			if g.TraceVerified || g.TraceMismatchCount != 1 {
				t.Fatalf("expected non-terminal submission trace to fail verification, got %+v", g)
			}
		case "tool-failure:cross-campaign-real":
			foundCrossCampaign = true
			if g.TraceVerified || g.TraceMismatchCount != 1 || g.Hits != 0 {
				t.Fatalf("expected cross-campaign real submission citation to fail verification, got %+v", g)
			}
		}
	}
	if !foundHallucinated || !foundNonTerminal || !foundCrossCampaign {
		t.Fatalf("missing expected friction groups: hallucinated=%v nonTerminal=%v crossCampaign=%v (got %+v)",
			foundHallucinated, foundNonTerminal, foundCrossCampaign, suite.Frictions)
	}

	// Empty ledger (0 submissions total) must ALSO reject agent frictions citing fabricated submission IDs.
	emptyPath := filepath.Join(t.TempDir(), "empty_subs.db")
	edb, err := store.Open(emptyPath)
	if err != nil {
		t.Fatal(err)
	}
	_, _, _ = edb.RecordFriction(ctx, store.Friction{
		CampaignID: "c-empty", Source: store.FrictionAgent, Kind: "tool-failure",
		Signature: "tool-failure:empty-ledger-fake", Text: "fake sub on empty ledger",
		Evidence: "x", Submissions: []string{"nonexistent-s1"},
	})
	edb.Close()
	esuite, err := AuditLedgerPaths(ctx, []string{emptyPath}, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(esuite.Frictions) != 1 || esuite.Frictions[0].TraceVerified {
		t.Fatalf("expected empty-ledger fabricated submission ID to fail trace verification, got %+v", esuite.Frictions)
	}
}

func TestAuditLeavesALedgerWithoutFrictionsUntouched(t *testing.T) {
	t.Parallel()
	p := filepath.Join(t.TempDir(), "campaigns.db")
	seedAuditTestLedger(t, p)
	db, err := store.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`DROP TABLE campaign_frictions; PRAGMA user_version = 7; PRAGMA wal_checkpoint(TRUNCATE);`); err != nil {
		t.Fatal(err)
	}
	db.Close()
	before, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	suite, err := AuditLedgerPaths(context.Background(), []string{p}, "")
	if err != nil || len(suite.Campaigns) == 0 || len(suite.Frictions) != 0 {
		t.Fatalf("audit of an old ledger: %v %+v", err, suite.Summary)
	}
	if after, _ := os.ReadFile(p); string(after) != string(before) {
		t.Error("the audit changed the ledger file")
	}
}
