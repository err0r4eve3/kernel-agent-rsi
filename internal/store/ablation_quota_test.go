package store

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
)

func TestAblationsAreFreeButBuyNoFreeScore(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "c.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	limit := int64(3)
	if err := db.CreateCampaign(ctx, Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	contract := CampaignContract{CampaignID: "c", BaselineSHA256: "b", MaxSubmissions: &limit}
	if err := db.CreateCampaignContract(ctx, contract); err != nil {
		t.Fatal(err)
	}
	submit := func(purpose, sha string) error {
		_, _, err := db.ReserveSubmission(ctx, Submission{CampaignID: "c", DedupKey: purpose + sha, SourceSHA256: sha, Purpose: purpose})
		return err
	}
	expect := func(step string, used, free int64) {
		t.Helper()
		c, err := db.GetCampaignContract(ctx, "c")
		if err != nil {
			t.Fatal(err)
		}
		u, err := getUsage(ctx, db.Raw(), c)
		if err != nil || u.Submissions != used || u.FreeAblations != free {
			t.Fatalf("%s: %+v %v, want used=%d free=%d", step, u, err, used, free)
		}
	}
	for i := range MaxFreeAblations {
		if err := submit("ablate", fmt.Sprint("a", i)); err != nil {
			t.Fatal(err)
		}
	}
	expect("free ablations", 0, MaxFreeAblations)
	if err := submit("score", "a0"); err != nil {
		t.Fatal(err)
	}
	expect("score of an ablated source", 1, MaxFreeAblations)
	if err := submit("ablate", "one too many"); err != nil {
		t.Fatal(err)
	}
	expect("ablation beyond the limit", 2, MaxFreeAblations)
	if err := submit("quick", "q"); err != nil {
		t.Fatal(err)
	}
	expect("quick", 3, MaxFreeAblations)
	if err := submit("score", "a1"); !errors.Is(err, ErrBudgetExhausted) {
		t.Fatalf("an ablation opened a spent budget for a score: %v", err)
	}
	if err := submit("score", "q"); err != nil {
		t.Fatalf("score after quick must stay free: %v", err)
	}
	expect("score after quick", 3, MaxFreeAblations)
}
