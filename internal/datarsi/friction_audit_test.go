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
	for _, src := range []string{store.FrictionEngine, store.FrictionAgent} {
		for _, sig := range []string{"slow-failure:x", "noisy-timing", "t0-repeat", "quick-score-flip", "infra:x", "tool:campaign_submit:x"} {
			if err := rsi.ValidateBehavioralRubric(frictionRubric(&FrictionGroup{Source: src, Signature: sig}, []string{"s1"})); err != nil {
				t.Errorf("%s %s: %v", src, sig, err)
			}
		}
	}
}

func TestAuditLeavesALedgerWithoutFrictionsUntouched(t *testing.T) {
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
