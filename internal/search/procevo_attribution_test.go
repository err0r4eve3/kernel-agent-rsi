package search

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestSettleSubmissionAttributionQuickMaturityAndPeakGate(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if err := db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{
		{Action: "add", Scope: "global", Section: "tiling", Content: "Use 1D single-row tiles on gfx1100."},
	}); err != nil {
		t.Fatal(err)
	}
	bullets, err := db.ListActivePlaybookBullets(ctx, "global", 10)
	if err != nil || len(bullets) != 1 {
		t.Fatalf("seed bullet failed: %v %+v", err, bullets)
	}
	bid := bullets[0].ID
	baseHelpful := bullets[0].HelpfulCount
	baseHarmful := bullets[0].HarmfulCount

	svc := &CampaignService{Root: dir}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "camp-procevo", Dir: dir, DB: db}}

	// 1. quick PASS_FASTER must stay TENTATIVE: no helpful bump and CreditedSHAs stays unlocked.
	quickSub := store.Submission{
		ID:           "sub-q1",
		CampaignID:   o.ID,
		Purpose:      campaign.PurposeQuick,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-flip",
		EvidenceRefs: []string{bid},
		ResultJSON:   `{"verdict":"PASS_FASTER","gain_vs_baseline_pct":18.0}`,
	}
	svc.settleSubmissionAttribution(ctx, o, quickSub)
	afterQuick, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	if afterQuick[0].HelpfulCount != baseHelpful || afterQuick[0].HarmfulCount != baseHarmful {
		t.Fatalf("quick PASS_FASTER should not bump helpful/harmful (base %d/%d), got %+v", baseHelpful, baseHarmful, afterQuick[0])
	}

	// 2. Same SHA failing full score (INCORRECT) must bump_harmful using tentative refs.
	scoreFail := store.Submission{
		ID:           "sub-s1",
		CampaignID:   o.ID,
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-flip",
		ResultJSON:   `{"verdict":"INCORRECT","stage":"check"}`,
	}
	svc.settleSubmissionAttribution(ctx, o, scoreFail)
	afterFail, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	if afterFail[0].HarmfulCount != baseHarmful+1 || afterFail[0].HelpfulCount != baseHelpful {
		t.Fatalf("score INCORRECT after quick PASS_FASTER should bump_harmful to %d (helpful %d), got %+v", baseHarmful+1, baseHelpful, afterFail[0])
	}

	// 3. Peak breakthrough (+30%) bumps helpful; later local recovery (+12%) below peak must NOT bump helpful.
	peakWin := store.Submission{
		ID:              "sub-peak",
		CampaignID:      o.ID,
		Purpose:         campaign.PurposeScore,
		State:           store.SubmissionDone,
		SourceSHA256:    "sha-peak",
		InjectedContext: []string{bid},
		ResultJSON:      `{"verdict":"GAIN","gain_vs_baseline_pct":30.0}`,
	}
	svc.settleSubmissionAttribution(ctx, o, peakWin)
	afterPeak, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	if afterPeak[0].HelpfulCount != baseHelpful+1 {
		t.Fatalf("peak win should bump helpful to %d, got %+v", baseHelpful+1, afterPeak[0])
	}

	recoveryWin := store.Submission{
		ID:              "sub-rec",
		CampaignID:      o.ID,
		Purpose:         campaign.PurposeScore,
		State:           store.SubmissionDone,
		SourceSHA256:    "sha-rec",
		InjectedContext: []string{bid},
		ResultJSON:      `{"verdict":"GAIN","gain_vs_baseline_pct":12.0}`,
	}
	svc.settleSubmissionAttribution(ctx, o, recoveryWin)
	afterRecovery, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	if afterRecovery[0].HelpfulCount != baseHelpful+1 {
		t.Fatalf("local recovery below prior peak should NOT bump helpful above %d, got %+v", baseHelpful+1, afterRecovery[0])
	}

	// 4. New global champion (+5% vs parent, +36.5% vs baseline) MUST bump helpful even though parent delta < 30%.
	newChamp := store.Submission{
		ID:              "sub-champ2",
		CampaignID:      o.ID,
		Purpose:         campaign.PurposeScore,
		State:           store.SubmissionDone,
		SourceSHA256:    "sha-champ2",
		InjectedContext: []string{bid},
		ResultJSON:      `{"verdict":"GAIN","gain_vs_parent_pct":5.0,"gain_vs_baseline_pct":36.5}`,
	}
	svc.settleSubmissionAttribution(ctx, o, newChamp)
	afterChamp2, _ := db.ListActivePlaybookBullets(ctx, "global", 10)
	if afterChamp2[0].HelpfulCount != baseHelpful+2 {
		t.Fatalf("new global champion (+36.5%% vs baseline, +5%% vs parent) should bump helpful to %d, got %+v", baseHelpful+2, afterChamp2[0])
	}
}
