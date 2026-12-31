package search

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// The betting test and the rule can disagree in both directions. Only the rule moves a card.
func TestShadowVerdictIsRecordedAndOnlyTheRuleEvicts(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	evictedAt := map[string]int{}
	for trial := 1; trial <= rsi.DefaultRatchetMinTrials; trial++ {
		for card, passed := range map[string]bool{"always fails": false, "nine of twenty": trial%2 == 0 && trial < 20} {
			out, err := updateRatchetPool(t.Context(), dir, fmt.Sprintf("%s-%d", card, trial), []string{card}, passed)
			if err != nil {
				t.Fatal(err)
			}
			for _, it := range out {
				evictedAt[it.ID] = trial
			}
		}
		if trial == rsi.DefaultRatchetMinTrials-1 {
			pool, err := readRatchetFile(store.RatchetPoolPath(dir))
			if err != nil || len(pool) != 2 {
				t.Fatalf("pool %+v err=%v, want both cards before the rule has enough trials", pool, err)
			}
			for _, it := range pool {
				if want := it.ID == "always fails"; it.Shadow == nil || it.Shadow.Unavailable != "" || it.Shadow.WouldEvict != want {
					t.Errorf("%s: shadow %+v, want would_evict=%t", it.ID, it.Shadow, want)
				}
			}
		}
	}
	gone, err := readRatchetFile(store.RatchetEvictedPath(dir))
	if err != nil || len(gone) != 2 || evictedAt["always fails"] != 20 || evictedAt["nine of twenty"] != 20 {
		t.Fatalf("evicted %+v at %v err=%v, want both cards evicted by the rule at trial 20", gone, evictedAt, err)
	}
	for _, it := range gone {
		if want := it.ID == "always fails"; it.EvictReason == "" || it.Shadow == nil || it.Shadow.Trials != 20 || it.Shadow.WouldEvict != want {
			t.Errorf("%s: reason %q shadow %+v, want both verdicts and would_evict=%t", it.ID, it.EvictReason, it.Shadow, want)
		}
	}
}

func TestEvictionEventCarriesBothVerdictsAfterReopen(t *testing.T) {
	t.Parallel()
	ctx, root := t.Context(), t.TempDir()
	svc, o := settlementFixture(t, root)
	dying := rsi.RatchetItem{ID: "note:n"}
	for range rsi.DefaultRatchetMinTrials - 1 {
		dying.AddOutcome(false)
	}
	if err := writeRatchetFile(store.RatchetPoolPath(store.RSIDir(root)), []rsi.RatchetItem{dying}); err != nil {
		t.Fatal(err)
	}
	if err := o.DB.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := o.DB.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", BaselineSHA256: "b", ConfigJSON: "{}"}); err != nil {
		t.Fatal(err)
	}
	svc.settleSubmissionAttribution(ctx, o, finishedScore(t, o, "sha", `{"verdict":"FAIL_CHECK"}`, []string{"note:n"}, nil))

	_, reopened := settlementFixture(t, root)
	evs, err := reopened.DB.ListRSIEvents(ctx)
	if err != nil {
		t.Fatal(err)
	}
	for _, ev := range evs {
		if ev.Kind != "evict" {
			continue
		}
		var detail struct {
			Rule   string            `json:"rule"`
			Shadow rsi.RatchetShadow `json:"shadow"`
		}
		if err := json.Unmarshal([]byte(ev.Detail), &detail); err != nil || detail.Rule != "negative_contribution" || !detail.Shadow.WouldEvict || detail.Shadow.Trials != 20 {
			t.Errorf("detail %s err=%v", ev.Detail, err)
		}
		return
	}
	t.Errorf("no eviction event in %+v", evs)
}
