package store

import (
	"context"
	"database/sql"
	"testing"
)

func admitPair(ctx context.Context, db *DB, p SlowFastPair) (int64, bool, string, error) {
	res, err := db.PromoteGain(ctx, GainPromotion{CampaignID: p.CampaignID, EvidenceID: p.BeforeSlice + ">" + p.AfterSlice, PairOnly: true, Pair: p})
	return res.PairID, res.PairAdded, res.Reason, err
}

func contractCampaign(t *testing.T) (context.Context, *DB) {
	t.Helper()
	ctx := t.Context()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := db.CreateCampaign(ctx, Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, CampaignContract{CampaignID: "c", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	return ctx, db
}

// positives counts what a reader finds with the query keys that production uses.
func positives(t *testing.T, ctx context.Context, db *DB) (pairs, edges, bullets int) {
	t.Helper()
	p, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{ArchTag: "gfx1100", BottleneckTag: "tiling", StrictHardwareVeto: true, Mode: "q2"})
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range p {
		if x.SpeedupPct != 40 {
			t.Errorf("speedup_pct must stay the latency reduction of 40%%, got %v", x.SpeedupPct)
		}
	}
	e, err := db.QueryExperienceEdges(ctx, "c", "", "gain", 10)
	if err != nil {
		t.Fatal(err)
	}
	b, err := db.ListActivePlaybookBullets(ctx, "global", 10)
	if err != nil {
		t.Fatal(err)
	}
	return len(p), len(e), len(b)
}

func TestOnlyAReviewedCampaignPromotesAndARejectionWithdraws(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	gain := GainPromotion{
		CampaignID: "c", EvidenceID: "c-s1", Strategy: "tiling",
		Pair:    SlowFastPair{BottleneckTag: "tiling", Family: "tiling", ArchTag: "gfx1100", BeforeSlice: "a", AfterSlice: "b", SOLDelta: 0.4, SpeedupPct: 40, Verified: true, MonotoneAllShapes: true},
		Bullets: []PlaybookDelta{{Scope: "global", Section: "win", Content: "tiling wins"}},
	}
	refused := func(when string) {
		t.Helper()
		res, err := db.PromoteGain(ctx, gain)
		if err != nil || res.Promoted || res.Reason == "" {
			t.Fatalf("%s: %+v err=%v", when, res, err)
		}
		if p, e, b := positives(t, ctx, db); p+e+b != 0 {
			t.Fatalf("%s: left %d pairs, %d edges, %d bullets", when, p, e, b)
		}
	}
	review := func(passed bool, verdict string) {
		t.Helper()
		if _, err := db.InsertReview(ctx, Review{CampaignID: "c", Kind: "claim", TargetID: "c-s1", Reviewer: ReviewerCloseGate, Verdict: verdict, Passed: passed, FindingsJSON: "[]"}); err != nil {
			t.Fatal(err)
		}
	}
	refused("active campaign")
	recordConfirmedRetest(t, db, "c", "c-s1")
	champion, reason := "c-s1", "finished"
	if err := db.UpdateCampaignProgress(ctx, "c", &champion, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	refused("closed without a review")
	review(true, "CONFIRMED")
	for i := range 2 { // the second call finds the evidence promoted already
		if res, err := db.PromoteGain(ctx, gain); err != nil || res.Promoted != (i == 0) {
			t.Fatalf("promotion %d: %+v err=%v", i, res, err)
		}
		if p, e, b := positives(t, ctx, db); p != 1 || e != 1 || b != 1 {
			t.Fatalf("promotion %d: %d pairs, %d edges, %d bullets", i, p, e, b)
		}
	}
	review(false, "NOT_SUPPORTED")
	refused("rejected claim")
}

func TestGainEdgeNeedsAPromotion(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if _, err := db.AddExperienceEdge(ctx, ExperienceEdge{CampaignID: "c", BottleneckTag: "x", Strategy: "x", Outcome: " GAIN "}); err == nil {
		t.Fatal("a gain edge was written without evidence")
	}
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{{Action: "add", Scope: "global", Section: "win", Content: "x"}}); err == nil {
		t.Fatal("a win bullet was written without evidence")
	}
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{{Action: "add", Scope: "c", Section: "verified-evidence", Content: "Evidence kb:1 drove x"}}); err == nil {
		t.Fatal("a verified-evidence bullet was written without PromoteGain")
	}
}

func TestVerifiedEvidenceBulletWithdrawnOnRejection(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	recordConfirmedRetest(t, db, "c", "c-s1")
	champion, reason := "c-s1", "finished"
	if err := db.UpdateCampaignProgress(ctx, "c", &champion, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	if _, err := db.InsertReview(ctx, Review{CampaignID: "c", Kind: "claim", TargetID: "c-s1", Reviewer: ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]"}); err != nil {
		t.Fatal(err)
	}
	if res, err := db.PromoteGain(ctx, GainPromotion{
		CampaignID: "c", EvidenceID: "c-s1", Strategy: "tiling",
		Pair: SlowFastPair{BottleneckTag: "tiling", Family: "tiling", ArchTag: "gfx1100", BeforeSlice: "a", AfterSlice: "b", SOLDelta: 0.3, SpeedupPct: 30, Verified: true, MonotoneAllShapes: true},
		Bullets: []PlaybookDelta{
			{Scope: "c", Section: "win", Content: "tiling win"},
			{Scope: "c", Section: "verified-evidence", Content: "Evidence kb:t1 drove tiling (+30.00% vs baseline on c-s1)"},
		},
	}); err != nil || !res.Promoted || res.Bullets != 2 {
		t.Fatalf("PromoteGain failed: %+v err=%v", res, err)
	}
	// Rejecting the campaign claim must deactivate both win and verified-evidence bullets.
	if _, err := db.InsertReview(ctx, Review{CampaignID: "c", Kind: "claim", TargetID: "c-s1", Reviewer: ReviewerCloseGate, Verdict: "NOT_SUPPORTED", Passed: false, FindingsJSON: "[]"}); err != nil {
		t.Fatal(err)
	}
	var active int
	if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM playbook_bullets WHERE scope = 'c' AND section IN ('win', 'verified-evidence') AND active = 1`).Scan(&active); err != nil {
		t.Fatal(err)
	}
	if active != 0 {
		t.Fatalf("expected 0 active positive bullets after rejection, got %d", active)
	}
}

func TestASubmissionScoresAPairOnce(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if err := db.CreateCampaign(ctx, Campaign{ID: "free"}); err != nil {
		t.Fatal(err)
	}
	id, ok, reason, err := admitPair(ctx, db, SlowFastPair{CampaignID: "free", BottleneckTag: "t", BeforeSlice: "a", AfterSlice: "b", Verified: true, MonotoneAllShapes: true})
	if err != nil || !ok {
		t.Fatalf("%s %v", reason, err)
	}
	fails := func() (n int) {
		if err := db.Raw().QueryRow(`SELECT consecutive_fails FROM slow_fast_pairs WHERE id = ?`, id).Scan(&n); err != nil {
			t.Fatal(err)
		}
		return n
	}
	for range 3 {
		if _, err := db.SettleAttribution(ctx, AttributionSettlement{SubmissionID: "s1", PairIDs: []int64{id}}); err != nil {
			t.Fatal(err)
		}
	}
	if n := fails(); n != 1 {
		t.Errorf("one submission counted %d failures", n)
	}
	if _, err := db.SettleAttribution(ctx, AttributionSettlement{SubmissionID: "s2", PairIDs: []int64{id}}); err != nil || fails() != 2 {
		t.Errorf("another submission must count: %d err=%v", fails(), err)
	}
}

// What a submission spent on the GPU counts even when its result is void. Only broken infrastructure is free.
func TestVoidWorkSpendsTheGPUBudget(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	for i, state := range []string{SubmissionVoid, SubmissionInfra, SubmissionDone} {
		s, _, err := db.ReserveSubmission(ctx, Submission{CampaignID: "c", DedupKey: state, Purpose: "score", SourceSHA256: string(rune('a' + i)), SourceExt: ".c", State: SubmissionQueued})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, s.ID, SubmissionOutcome{State: state, Reason: "x", GPUMillis: 1000}); err != nil {
			t.Fatal(err)
		}
	}
	u, err := db.GetCampaignUsage(ctx, "c")
	if err != nil || u.GPUMillis != 2000 {
		t.Fatalf("GPU usage %d ms, want 2000 (void and done), err=%v", u.GPUMillis, err)
	}
}

// A pair that two submissions support goes with the last of them.
func TestASharedPairLeavesWithItsLastEvidence(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if err := db.CreateCampaign(ctx, Campaign{ID: "free"}); err != nil {
		t.Fatal(err)
	}
	pair := SlowFastPair{BottleneckTag: "tiling", ArchTag: "gfx1100", BeforeSlice: "a", AfterSlice: "b", DiffHunk: "d", SpeedupPct: 40, Verified: true, MonotoneAllShapes: true}
	for i, id := range []string{"s1", "s2"} {
		if res, err := db.PromoteGain(ctx, GainPromotion{CampaignID: "free", EvidenceID: id, Strategy: "tiling", Pair: pair, SkipPair: i > 0}); err != nil || !res.Promoted {
			t.Fatalf("%s: %+v err=%v", id, res, err)
		}
	}
	for i, id := range []string{"s1", "s2"} {
		if err := db.RevokeGains(ctx, "free", []StaleGain{{EvidenceID: id, SubmissionID: id, BeforeSlice: "a", AfterSlice: "b", DiffHunk: "d"}}); err != nil {
			t.Fatal(err)
		}
		if p, _, _ := positives(t, ctx, db); p != 1-i {
			t.Fatalf("after the withdrawal of %s: %d pairs, want %d", id, p, 1-i)
		}
	}
}

// Citing a bullet stamps the citing campaign on it. That must not make the bullet its own.
func TestWithdrawalSparesCitedBulletsOfOtherCampaigns(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	add := func(scope, campaign, submission, content string) {
		t.Helper()
		err := db.WithTx(ctx, func(conn *sql.Conn) error {
			_, err := applyPlaybookDelta(ctx, conn, 0, PlaybookDelta{Action: "add", Scope: scope, Section: "win", Content: content, CampaignID: campaign, SubmissionID: submission}, nowUTC())
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	// Rows as they were written before provenance: one copy in the scope of the campaign and one global.
	for _, w := range []struct{ campaign, content string }{{"y", "y wins"}, {"c", "c wins"}} {
		add(w.campaign, w.campaign, w.campaign+"-s1", w.content)
		add("global", w.campaign, w.campaign+"-s1", w.content)
	}
	if _, err := db.Raw().ExecContext(ctx, `UPDATE playbook_bullets SET last_campaign_id = 'c', last_submission_id = 'c-s1' WHERE scope = 'global'`); err != nil {
		t.Fatal(err)
	}
	global := func() (out []string) {
		t.Helper()
		bullets, err := db.ListActivePlaybookBullets(ctx, "global", 10)
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range bullets {
			out = append(out, b.Content)
		}
		return out
	}
	if n := len(global()); n != 2 {
		t.Fatalf("fixture has %d global bullets", n)
	}
	// The failed submission x-s1 only cited the bullet of campaign y.
	if _, err := db.Raw().ExecContext(ctx, `UPDATE playbook_bullets SET last_campaign_id = 'x', last_submission_id = 'x-s1' WHERE content = 'y wins' AND scope = 'global'`); err != nil {
		t.Fatal(err)
	}
	if err := db.RevokeGains(ctx, "x", []StaleGain{{EvidenceID: "x-s1", SubmissionID: "x-s1"}}); err != nil {
		t.Fatal(err)
	}
	if got := global(); len(got) != 2 {
		t.Fatalf("a citing submission withdrew a bullet: %q left", got)
	}
	// Campaign c has a contract and is still active, so its gains are withdrawn as a whole.
	if err := db.RevokeGains(ctx, "c", nil); err != nil {
		t.Fatal(err)
	}
	if got := global(); len(got) != 1 || got[0] != "y wins" {
		t.Fatalf("active global bullets %q, want only the one of campaign y", got)
	}
}

// An imported win keeps its origin, and importing an old export does not bring back a withdrawn win.
func TestImportedWinsAreOnRecord(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	win := GainPromotion{CampaignID: "imported-bundle", EvidenceID: "bundle:1", WinsOnly: true, Bullets: []PlaybookDelta{{Scope: "global", Section: "win", Content: "tiling wins"}}}
	for i := range 3 {
		if _, err := db.PromoteGain(ctx, win); err != nil {
			t.Fatal(err)
		}
		if _, _, b := positives(t, ctx, db); b != 1-min(i, 1) {
			t.Fatalf("import %d: %d active wins", i, b)
		}
		if err := db.RevokeGains(ctx, "imported-bundle", []StaleGain{{EvidenceID: "bundle:1"}}); err != nil {
			t.Fatal(err)
		}
	}
	win.CampaignID = "c" // still active
	if res, err := db.PromoteGain(ctx, win); err != nil || res.Promoted {
		t.Fatalf("an open campaign took an imported win: %+v err=%v", res, err)
	}
}

// Schema 14 wrote gain edges without provenance. The next pass takes such an edge over.
func TestALegacyGainEdgeIsNotDoubled(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if err := db.CreateCampaign(ctx, Campaign{ID: "free"}); err != nil {
		t.Fatal(err)
	}
	err := db.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := insertExperienceEdge(ctx, conn, ExperienceEdge{CampaignID: "free", BottleneckTag: "t", Strategy: "t", Outcome: "gain", EvidenceNodeID: "s1"})
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	pair := SlowFastPair{BottleneckTag: "t", BeforeSlice: "a", AfterSlice: "b", Verified: true, MonotoneAllShapes: true}
	if res, err := db.PromoteGain(ctx, GainPromotion{CampaignID: "free", EvidenceID: "s1", Strategy: "t", Pair: pair}); err != nil || !res.Promoted {
		t.Fatalf("%+v err=%v", res, err)
	}
	if e, err := db.QueryExperienceEdges(ctx, "free", "", "gain", 10); err != nil || len(e) != 1 {
		t.Fatalf("%d gain edges, want 1 (err=%v)", len(e), err)
	}
}

func recordConfirmedRetest(t *testing.T, db *DB, cid, champion string) {
	t.Helper()
	ctx := t.Context()
	sub, _, err := db.ReserveSubmission(ctx, Submission{CampaignID: cid, DedupKey: "confirm-" + champion, Purpose: PurposeConfirm, SourceSHA256: "s", SourceExt: ".c"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = db.FinishSubmission(ctx, sub.ID, SubmissionOutcome{State: SubmissionDone, ResultJSON: `{"verdict":"CONFIRMED","champion":"` + champion + `"}`})
	if err != nil {
		t.Fatal(err)
	}
}

func TestGainGateRequiresTheReviewedRetest(t *testing.T) {
	t.Parallel()
	for _, retest := range []string{"", "other"} {
		ctx, db := contractCampaign(t)
		if retest != "" {
			recordConfirmedRetest(t, db, "c", "win")
			recordConfirmedRetest(t, db, "c", retest)
		}
		if _, err := db.InsertReview(ctx, Review{CampaignID: "c", Kind: "claim", TargetID: "win", Reviewer: ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true}); err != nil {
			t.Fatal(err)
		}
		if err := db.UpdateCampaignProgress(ctx, "c", new("win"), 0, "closed", new("finished")); err != nil {
			t.Fatal(err)
		}
		if ok, _, err := db.GainGate(ctx, "c"); err != nil || ok {
			t.Fatalf("retest=%q ok=%v err=%v", retest, ok, err)
		}
	}
}

func TestMigrateUnknownArchPreservesProvenanceForRevokeGains(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, Campaign{ID: "c-legacy"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, Campaign{ID: "c-known"}); err != nil {
		t.Fatal(err)
	}
	pair := SlowFastPair{BottleneckTag: "tiling", BeforeSlice: "a", AfterSlice: "b", Verified: true, MonotoneAllShapes: true}
	if res, err := db.PromoteGain(ctx, GainPromotion{
		CampaignID: "c-legacy",
		EvidenceID: "ev-legacy",
		Strategy:   "tiling",
		Pair:       pair,
		Bullets: []PlaybookDelta{
			{Scope: "global", Section: "win", Content: "Verified gain [unknown-arch] tiling rule"},
		},
	}); err != nil || !res.Promoted {
		t.Fatalf("PromoteGain c-legacy: %+v err=%v", res, err)
	}
	pair2 := SlowFastPair{BottleneckTag: "tiling", BeforeSlice: "a2", AfterSlice: "b2", Verified: true, MonotoneAllShapes: true}
	if res, err := db.PromoteGain(ctx, GainPromotion{
		CampaignID: "c-known",
		EvidenceID: "ev-known",
		Strategy:   "tiling",
		Pair:       pair2,
		Bullets: []PlaybookDelta{
			{Scope: "global", Section: "win", Content: "Verified gain [sm_89] tiling rule"},
		},
	}); err != nil || !res.Promoted {
		t.Fatalf("PromoteGain c-known: %+v err=%v", res, err)
	}
	// Revoke c-known first so surviving target has active=0 before merge; c-legacy is still active and merges into it.
	if err := db.RevokeGains(ctx, "c-known", []StaleGain{{EvidenceID: "ev-known"}}); err != nil {
		t.Fatal(err)
	}
	mrep, err := db.MigrateUnknownArch(ctx, "sm_89")
	if err != nil {
		t.Fatal(err)
	}
	if mrep.PlaybookMergedDupes != 1 {
		t.Fatalf("expected 1 merged dupe, got %+v", mrep)
	}
	bullets, err := db.ListActivePlaybookBullets(ctx, "global", 10)
	if err != nil || len(bullets) != 1 {
		t.Fatalf("expected 1 active global bullet after merge, got %d (err=%v)", len(bullets), err)
	}
	// Revoking c-legacy must now withdraw the merged bullet via migrated experience_provenance!
	if err := db.RevokeGains(ctx, "c-legacy", []StaleGain{{EvidenceID: "ev-legacy"}}); err != nil {
		t.Fatal(err)
	}
	after, err := db.ListActivePlaybookBullets(ctx, "global", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(after) != 0 {
		t.Fatalf("expected merged bullet deactivated after revoking c-legacy provenance, still active: %+v", after)
	}
}

// An older version cut slices at a byte, which could leave a part of a character. Such a pair is still the same pair.
func TestAPairWithASplitCharacterIsFoundAgain(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if err := db.CreateCampaign(ctx, Campaign{ID: "free"}); err != nil {
		t.Fatal(err)
	}
	err := db.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := insertSlowFastPair(ctx, conn, SlowFastPair{CampaignID: "free", BottleneckTag: "tiling", ArchTag: "gfx1100", SpeedupPct: 40, BeforeSlice: "a", AfterSlice: "b // 寄存器"[:len("b // 寄存器")-1], DiffHunk: "d", Verified: true, MonotoneAllShapes: true})
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if p, _, _ := positives(t, ctx, db); p != 1 {
		t.Fatalf("want one old pair, got %d", p)
	}
	if err := db.RevokeGains(ctx, "free", []StaleGain{{EvidenceID: "s1", SubmissionID: "s1", BeforeSlice: "a", AfterSlice: "b // 寄存", DiffHunk: "d"}}); err != nil {
		t.Fatal(err)
	}
	if p, _, _ := positives(t, ctx, db); p != 0 {
		t.Fatalf("the overturned pair is still active: %d", p)
	}
}
