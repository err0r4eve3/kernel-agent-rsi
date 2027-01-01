package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCheckEarlyWinThresholdAndNonRegression(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	srcDir := filepath.Join(root, "ew-test", "sources")
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	src := "def forward(x):\n    return x\n"
	sha := hashContent(src)
	if err := os.WriteFile(filepath.Join(srcDir, sha+".py"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := db.CreateCampaign(ctx, store.Campaign{
		ID:    "ew-test",
		Name:  "ew-test",
		State: "active",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "ew-test",
		BaselineSHA256: sha,
		ConfigJSON:     `{"optimize":{"control_path":"ref.py","cases":[1,2]}}`,
	}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}

	recordScore := func(subID string, out ScoreOutcome) {
		t.Helper()
		raw, _ := json.Marshal(out)
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "ew-test",
			DedupKey:     subID,
			Purpose:      campaign.PurposeScore,
			SourceSHA256: sha,
			SourceExt:    ".py",
			State:        store.SubmissionQueued,
			Family:       "swizzle",
		})
		if err != nil {
			t.Fatalf("%s reserve: %v", subID, err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, "ew-test", "w1"); err != nil {
			t.Fatalf("%s claim: %v", subID, err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			GPUMillis:  100,
			ResultJSON: string(raw),
		}); err != nil {
			t.Fatalf("%s finish: %v", subID, err)
		}
	}

	// Score with 90% roofline BUT one regressed case must NOT trigger early win.
	recordScore("s1", ScoreOutcome{
		Verdict:             "GAIN",
		Accepted:            true,
		PhysicalRooflinePct: 90.0,
		GainPct:             20.0,
		Cases: []CaseOutcome{
			{Case: 1, GainPct: 30.0},
			{Case: 2, GainPct: -2.0},
		},
	})
	// A result that lists no cases says nothing about a regressed case.
	recordScore("s0", ScoreOutcome{Verdict: "GAIN", Accepted: true, PhysicalRooflinePct: 95, GainPct: 30})
	ew, err := svc.CheckEarlyWin(ctx, "ew-test", 88.0)
	if err != nil {
		t.Fatal(err)
	}
	if ew.Reached {
		t.Fatalf("expected early-win false when a case regressed, got %+v", ew)
	}

	// Accepted score >= 88% with zero regressions triggers early win.
	recordScore("s2", ScoreOutcome{
		Verdict:             "GAIN",
		Accepted:            true,
		PhysicalRooflinePct: 91.5,
		GainPct:             28.0,
		Cases: []CaseOutcome{
			{Case: 1, GainPct: 32.0},
			{Case: 2, GainPct: 24.0},
		},
	})
	ew, err = svc.CheckEarlyWin(ctx, "ew-test", 88.0)
	if err != nil {
		t.Fatal(err)
	}
	if !ew.Reached || ew.PhysicalRooflinePct != 91.5 {
		t.Fatalf("expected early-win reached with 91.5%% roofline, got %+v", ew)
	}
}
