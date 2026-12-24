package relay

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestBuildDigestAndSyncFromActiveCampaignLedger(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	dbPath := filepath.Join(root, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	if err := db.EnsureCampaign(ctx, "camp-c600", "camp-c600"); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "camp-c600",
		BaselineSHA256: strings.Repeat("a", 64),
	}); err != nil {
		t.Fatal(err)
	}
	subScore, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "sub-001",
		CampaignID:   "camp-c600",
		DedupKey:     "dk-score-001",
		Purpose:      "score",
		ParentID:     "root",
		SourceSHA256: strings.Repeat("b", 64),
		SourceExt:    ".cu",
		Family:       "H1/tile_swizzle",
		CasesJSON:    "[1,2]",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subScore.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":32.5,"cases":[{"case":1,"verdict":"GAIN","candidate_us":45.2},{"case":2,"verdict":"GAIN","candidate_us":88.4}]}`,
	}); err != nil {
		t.Fatal(err)
	}
	subConf, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID:           "sub-002",
		CampaignID:   "camp-c600",
		DedupKey:     "dk-confirm-002",
		Purpose:      store.PurposeConfirm,
		ParentID:     "sub-001",
		SourceSHA256: strings.Repeat("b", 64),
		SourceExt:    ".cu",
		Family:       "H1/tile_swizzle",
		CasesJSON:    "[1,2]",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subConf.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"` + subScore.ID + `","gain_vs_baseline_pct":31.0,"retested":[{"id":"` + subScore.ID + `","confirmed":true,"gain_vs_baseline_pct":31.0}]}`,
	}); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()

	q := Queue{Path: filepath.Join(root, "cards.json")}
	if _, err := q.Enqueue([]Card{{ID: "H1", Title: "2D L2 CTA swizzle", Family: "tile_swizzle"}}, "test"); err != nil {
		t.Fatalf("q.Enqueue: %v", err)
	}
	if _, err := q.Reserve(false); err != nil {
		t.Fatalf("q.Reserve: %v", err)
	}

	changed, err := q.Sync(root)
	if err != nil || changed != 1 {
		t.Fatalf("expected Sync against campaign root to update 1 card, changed=%d err=%v", changed, err)
	}
	cards, err := q.Load()
	if err != nil || len(cards) != 1 || cards[0].Status != StatusGain {
		t.Fatalf("expected card H1 promoted to StatusGain, got %+v (err=%v)", cards, err)
	}

	digest, err := BuildDigest(DigestInput{
		Goal:        "Optimize prefill_dense",
		SummaryPath: dbPath,
		Queue:       q,
	})
	if err != nil {
		t.Fatalf("BuildDigest from campaigns.db: %v", err)
	}
	if !strings.Contains(digest, "31.00%") || !strings.Contains(digest, "confirmed") {
		t.Fatalf("expected confirmed 31.00%% gain in relay digest:\n%s", digest)
	}
}
