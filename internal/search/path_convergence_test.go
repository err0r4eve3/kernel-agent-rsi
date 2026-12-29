package search

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestDefaultOptimizeConfigFlushAdaptiveAndEffectiveSeed(t *testing.T) {
	cfg := DefaultCampaignOptimizeConfig()
	if cfg.FlushBytes != 0 {
		t.Fatalf("expected DefaultCampaignOptimizeConfig().FlushBytes == 0 for adaptive L2 sizing, got %d", cfg.FlushBytes)
	}
	if got := cfg.EffectiveSeed(); got != 20260101 {
		t.Fatalf("expected default EffectiveSeed 20260101, got %d", got)
	}
	cfg.Seed = 77
	if got := cfg.EffectiveSeed(); got != 77 {
		t.Fatalf("expected explicit EffectiveSeed 77, got %d", got)
	}
	sc := cfg.BuildScreenConfig(context.Background(), "cand.py")
	if sc.EarlyStopLambda == nil || *sc.EarlyStopLambda != 0.5 {
		t.Fatalf("expected BuildScreenConfig EarlyStopLambda=0.5, got %v", sc.EarlyStopLambda)
	}
	cfg.DeviceIndices = []int{3}
	cfg.DisableEarlyStop = true
	sc2 := cfg.BuildScreenConfig(context.Background(), "cand.py")
	if sc2.DeviceIndex != 3 || sc2.EarlyStopLambda != nil {
		t.Fatalf("expected DeviceIndex=3 and EarlyStopLambda=nil, got dev=%d lam=%v", sc2.DeviceIndex, sc2.EarlyStopLambda)
	}
}

func TestListActiveRecurringFrictionsCrossCampaign(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, cid := range []string{"c1", "c2"} {
		if err := db.CreateCampaign(ctx, store.Campaign{ID: cid, State: "active"}); err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.RecordFriction(ctx, store.Friction{
			CampaignID: cid,
			Source:     store.FrictionAgent,
			Kind:       "tool-failure",
			PatternKey: "eval.timeout",
			Signature:  "eval:timeout",
			Text:       "eval timed out",
		}); err != nil {
			t.Fatal(err)
		}
	}
	got, err := db.ListActiveRecurringFrictions(ctx, "c2", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Hits != 2 || !got[0].CrossCampaign || got[0].CampaignID != "c2" {
		t.Fatalf("expected 1 cross-campaign recurring friction (hits=2, c2), got %+v", got)
	}
}
