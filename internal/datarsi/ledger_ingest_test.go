package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestIngestCampaignLedgerVaGConfirmedVsUnconfirmedAndFrictionTraceGate(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// Campaign 1: unconfirmed score GAIN + real T0 failure + fabricated-submission friction.
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-unconf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "camp-unconf", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: "u-base",
	}); err != nil {
		t.Fatal(err)
	}
	sGain, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-unconf-s0001", CampaignID: "camp-unconf", DedupKey: "u1", Purpose: "score",
		ParentID: "root", SourceSHA256: "u-win", SourceExt: ".py", Family: "split_kv", Hypothesis: "unconfirmed split_kv",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sGain.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":52.0,"weighted_sol":0.82}`,
	}); err != nil {
		t.Fatal(err)
	}
	sT0, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-unconf-s0002", CampaignID: "camp-unconf", DedupKey: "u2", Purpose: "quick",
		ParentID: "root", SourceSHA256: "u-bad", SourceExt: ".py", Family: "warp", Hypothesis: "32-bit mask",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, sT0.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ZeroGPUT0:  true,
		Reason:     "KP11 0xffffffff mask on warp64",
		ResultJSON: `{"verdict":"REJECTED_T0","reason":"KP11 0xffffffff mask on warp64"}`,
	}); err != nil {
		t.Fatal(err)
	}
	// Unverified friction pointing to non-existent submission ID must NOT enter failure clusters.
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID:  "camp-unconf",
		Source:      store.FrictionAgent,
		Kind:        "tool-failure",
		Signature:   "fake-trace-claim",
		Text:        "bogus submission trace",
		Submissions: []string{"camp-unconf-s9999"},
	}); err != nil {
		t.Fatal(err)
	}

	repU, err := IngestCampaignLedger(ctx, db, "", IngestOptions{CampaignID: "camp-unconf"})
	if err != nil {
		t.Fatalf("IngestCampaignLedger(camp-unconf): %v", err)
	}
	if repU.MaskedCount != 1 || repU.AntiHackCount != 1 {
		t.Fatalf("expected 1 masked positive + 1 unmasked T0 negative, got %+v", repU)
	}
	trajsU, err := ListTrajectories(ctx, db, "camp-unconf")
	if err != nil {
		t.Fatal(err)
	}
	foundMaskedGain := false
	for _, tr := range trajsU {
		if tr.EpisodeID == "camp-unconf-s0001" {
			if !tr.MaskSample || tr.MaskReason != "unconfirmed_campaign" {
				t.Fatalf("expected MaskSample=true MaskReason=unconfirmed_campaign, got %+v", tr)
			}
			foundMaskedGain = true
		}
	}
	if !foundMaskedGain {
		t.Fatal("missing camp-unconf-s0001 trajectory")
	}
	// CurateOnline & DistillCampaign must admit 0 positive pairs/cards from unconfirmed campaign.
	curU, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "camp-unconf"})
	if err != nil {
		t.Fatal(err)
	}
	if curU.PairsAdded != 0 {
		t.Fatalf("unconfirmed campaign leaked into slow_fast_pairs: %+v", curU)
	}
	cardsUnconf := t.TempDir()
	distU, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "camp-unconf",
		Hardware:   HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32"},
		OutDir:     cardsUnconf,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if distU.Processed != 1 {
		t.Fatalf("expected only the 1 unmasked T0 negative processed (masked GAIN skipped), got %+v", distU)
	}
	for _, wf := range distU.WrittenFiles {
		rawCard, _ := os.ReadFile(wf)
		if strings.Contains(string(rawCard), `"technique-card"`) {
			t.Fatalf("unconfirmed positive leaked as technique-card: %s", string(rawCard))
		}
	}
	// Unverified friction must not appear in failure clusters.
	clustersU, err := ListFailureClusters(ctx, db, "camp-unconf", 1, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, cl := range clustersU {
		if strings.Contains(cl.ClusterID, "fake-trace-claim") {
			t.Fatalf("unverified agent trace friction leaked into failure clusters: %+v", cl)
		}
	}

	// Campaign 2: CONFIRMED campaign with stored sources + trace-verified friction.
	campDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(campDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(campDir, "sources", "c-base.py"), []byte("def k():\n    return 1\n"), 0o644)
	_ = os.WriteFile(filepath.Join(campDir, "sources", "c-fast.py"), []byte("def k():\n    # split_kv wave32\n    return 2\n"), 0o644)

	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-conf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "camp-conf", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: "c-base",
	}); err != nil {
		t.Fatal(err)
	}
	sQuick, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-conf-s0001", CampaignID: "camp-conf", DedupKey: "c1", Purpose: "quick",
		ParentID: "root", ParentSHA256: "c-base", SourceSHA256: "c-fast", SourceExt: ".py", Family: "split_kv",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db.FinishSubmission(ctx, sQuick.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"PASS_FASTER","gain_vs_baseline_pct":31.0}`,
	})
	sScore, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-conf-s0002", CampaignID: "camp-conf", DedupKey: "c2", Purpose: "score",
		ParentID: "root", ParentSHA256: "c-base", SourceSHA256: "c-fast", SourceExt: ".py", Family: "split_kv",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db.FinishSubmission(ctx, sScore.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":29.5,"weighted_sol":0.74}`,
	})
	sConf, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-conf-s0003", CampaignID: "camp-conf", DedupKey: "c3", Purpose: store.PurposeConfirm,
		ParentID: sScore.ID, SourceSHA256: "c-fast", SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db.FinishSubmission(ctx, sConf.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"camp-conf-s0002","gain_vs_baseline_pct":29.1}`,
	})
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID:  "camp-conf",
		Source:      store.FrictionEngine,
		Kind:        "wasted-effort",
		Signature:   "t0-repeat:KP19",
		Text:        "repeated KP19 PTX asm on rocm",
		Submissions: []string{"camp-conf-s0002"},
	}); err != nil {
		t.Fatal(err)
	}

	repC, err := IngestCampaignLedger(ctx, db, campDir, IngestOptions{CampaignID: "camp-conf"})
	if err != nil {
		t.Fatalf("IngestCampaignLedger(camp-conf): %v", err)
	}
	// sQuick (quick_screen_unconfirmed) is masked; sScore (confirmed score GAIN) is unmasked!
	if repC.MaskedCount != 1 {
		t.Fatalf("expected 1 masked quick screen and unmasked confirmed score, got %+v", repC)
	}
	curC, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "camp-conf"})
	if err != nil {
		t.Fatal(err)
	}
	if curC.PairsAdded != 1 {
		t.Fatalf("expected 1 slow->fast pair from confirmed score submission, got %+v", curC)
	}
	pairsC, err := db.QuerySlowFastPairs(ctx, "camp-conf", "", "", 10)
	if err != nil || len(pairsC) != 1 || !strings.Contains(pairsC[0].DiffHunk, "+    # split_kv wave32") {
		t.Fatalf("expected unified diff from stored sources in slow_fast_pair, got %+v err=%v", pairsC, err)
	}
	clustersC, err := ListFailureClusters(ctx, db, "camp-conf", 1, false)
	if err != nil || len(clustersC) == 0 {
		t.Fatalf("expected trace-verified engine friction folded into failure clusters, got %+v err=%v", clustersC, err)
	}

	// A closing review that does not support the claim takes the campaign out of the confirmed experience.
	if _, err := db.InsertReview(ctx, store.Review{CampaignID: "camp-conf", Kind: "claim", TargetID: "camp-conf-s0002", Reviewer: store.ReviewerCloseGate, Verdict: "NOT_SUPPORTED"}); err != nil {
		t.Fatal(err)
	}
	repR, err := IngestCampaignLedger(ctx, db, campDir, IngestOptions{CampaignID: "camp-conf"})
	if err != nil || repR.MaskedCount != 2 {
		t.Fatalf("a rejected claim must mask the score too, got %+v err=%v", repR, err)
	}
}
