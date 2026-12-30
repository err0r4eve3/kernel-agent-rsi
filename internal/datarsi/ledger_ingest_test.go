package datarsi

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestIngestCampaignLedgerVaGConfirmedVsUnconfirmedAndFrictionTraceGate(t *testing.T) {
	t.Parallel()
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
	// Unverified friction must not appear in failure clusters (check both raw signature and derived pattern key).
	clustersU, err := ListFailureClusters(ctx, db, "camp-unconf", 1, false)
	if err != nil {
		t.Fatal(err)
	}
	unverifiedPattern := store.DerivePatternKey("tool-failure", "", "fake-trace-claim", "bogus submission trace", "")
	for _, cl := range clustersU {
		if strings.Contains(cl.ClusterID, "fake-trace-claim") ||
			(unverifiedPattern != "" && strings.Contains(cl.ClusterID, unverifiedPattern)) ||
			strings.Contains(cl.Signature, "fake-trace-claim") ||
			strings.Contains(strings.Join(cl.SampleTraces, "\n"), "bogus submission trace") {
			t.Fatalf("unverified agent trace friction leaked into failure clusters (pattern=%q): %+v", unverifiedPattern, cl)
		}
	}

	// Campaign 2: CONFIRMED campaign with stored sources + trace-verified friction.
	campDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(campDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	baseSHA := writeLedgerSource(t, campDir, "def k():\n    return 1\n")
	fastSHA := writeLedgerSource(t, campDir, "def k():\n    # split_kv wave32\n    return 2\n")

	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-conf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "camp-conf", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: baseSHA,
	}); err != nil {
		t.Fatal(err)
	}
	sQuick, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-conf-s0001", CampaignID: "camp-conf", DedupKey: "c1", Purpose: "quick",
		ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: fastSHA, SourceExt: ".py", Family: "split_kv",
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
		ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: fastSHA, SourceExt: ".py", Family: "split_kv",
	})
	if err != nil {
		t.Fatal(err)
	}
	_, _ = db.FinishSubmission(ctx, sScore.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":29.5,"weighted_sol":0.74,"cases":[{"case":10,"verdict":"GAIN","gain_pct":29.5}]}`,
	})
	sConf, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "camp-conf-s0003", CampaignID: "camp-conf", DedupKey: "c3", Purpose: store.PurposeConfirm,
		ParentID: sScore.ID, SourceSHA256: fastSHA, SourceExt: ".py",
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

	// Before the campaign closes with a supported claim, its re-tested gain teaches nothing.
	if rep, err := IngestCampaignLedger(ctx, db, campDir, IngestOptions{CampaignID: "camp-conf"}); err != nil || rep.MaskedCount != 2 {
		t.Fatalf("an open campaign must keep its gains masked, got %+v err=%v", rep, err)
	}
	if cur, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "camp-conf"}); err != nil || cur.PairsAdded != 0 {
		t.Fatalf("an open campaign must not add pairs, got %+v err=%v", cur, err)
	}
	if _, err := db.InsertReview(ctx, store.Review{CampaignID: "camp-conf", Kind: "claim", TargetID: "camp-conf-s0002", Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpdateCampaignProgress(ctx, "camp-conf", new("camp-conf-s0002"), 0, "closed", new("done")); err != nil {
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
	// The rejection also withdraws what the campaign had already added.
	pairs, err := db.QuerySlowFastPairs(ctx, "camp-conf", "", "", 10)
	if err != nil || len(pairs) != 0 {
		t.Fatalf("a rejected campaign keeps %d pairs, err=%v", len(pairs), err)
	}
	edges, err := db.QueryExperienceEdges(ctx, "camp-conf", "", "gain", 10)
	if err != nil || len(edges) != 0 {
		t.Fatalf("a rejected campaign keeps %d gain edges, err=%v", len(edges), err)
	}
	for _, scope := range []string{"camp-conf", "global"} {
		bullets, err := db.ListActivePlaybookBullets(ctx, scope, 20)
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range bullets {
			if b.Section == "win" {
				t.Fatalf("a rejected campaign keeps the bullet %q", b.Content)
			}
		}
	}
}

// A submission that never reached the timer has no speedup, whatever its parent gained.
func TestUntimedChildGetsNoSlowdown(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	for _, s := range []struct{ id, parent, result string }{
		{"c-s0001", "root", `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":30}`},
		{"c-s0002", "c-s0001", `{"verdict":"REJECTED_T0","reason":"missing return"}`},
		{"c-s0003", "c-s0001", `{"verdict":"REGRESSION","gain_vs_baseline_pct":16}`},
	} {
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{ID: s.id, CampaignID: "c", DedupKey: s.id, Purpose: "score", ParentID: s.parent, SourceSHA256: s.id, SourceExt: ".py"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: s.result}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := IngestCampaignLedger(ctx, db, "", IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	trajs, err := ListTrajectories(ctx, db, "c")
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]float64{}
	for _, tr := range trajs {
		got[tr.EpisodeID] = tr.SpeedupPct
	}
	if v, ok := got["c-s0002"]; !ok || v != 0 {
		t.Errorf("untimed child: speedup %v (stored: %t), want 0", v, ok)
	}
	if v := got["c-s0003"]; v >= 0 {
		t.Errorf("a measured slower child must keep its slowdown, got %v", v)
	}
}

// Along the lineage of a re-tested champion every step teaches its own share, and the shares multiply to the re-test.
func TestLineageOfTheChampionSharesTheRetestedGain(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	dir := t.TempDir()
	baseSHA := writeLedgerSource(t, dir, "baseline\n")
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: baseSHA}); err != nil {
		t.Fatal(err)
	}
	for _, s := range []struct{ id, parent, purpose, result string }{
		{"c-s0001", "root", "score", `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":50}`},
		{"c-s0002", "c-s0001", "score", `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":55,"gain_vs_parent_pct":10}`},
		{"c-s0003", "c-s0002", store.PurposeConfirm, `{"verdict":"CONFIRMED","champion":"c-s0002","gain_vs_baseline_pct":55}`},
	} {
		if _, _, err := db.ReserveSubmission(ctx, store.Submission{ID: s.id, CampaignID: "c", DedupKey: s.id, Purpose: s.purpose, ParentID: s.parent, SourceSHA256: writeLedgerSource(t, dir, s.id+"\n"), EvidenceRefs: []string{"doc-" + s.id}, SourceExt: ".py"}); err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, s.id, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: s.result}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := db.InsertReview(ctx, store.Review{CampaignID: "c", Kind: "claim", TargetID: "c-s0002", Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpdateCampaignProgress(ctx, "c", new("c-s0002"), 0, "closed", new("done")); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestCampaignLedger(ctx, db, dir, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	trajs, err := ListTrajectories(ctx, db, "c")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]float64{"c-s0001": 50, "c-s0002": 10}
	for _, tr := range trajs {
		if w, ok := want[tr.EpisodeID]; ok {
			delete(want, tr.EpisodeID)
			if math.Abs(tr.SpeedupPct-w) > 1e-6 || !tr.Evidence.Confirmed {
				t.Errorf("%s: %v%% (confirmed %t), want %v%%", tr.EpisodeID, tr.SpeedupPct, tr.Evidence.Confirmed, w)
			}
		}
	}
	if len(want) != 0 {
		t.Errorf("missing steps %v", want)
	}
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	bullets, err := db.ListActivePlaybookBullets(ctx, "c", 100)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bullets {
		if b.Section == "verified-evidence" && strings.Contains(b.Content, "doc-c-s0002") {
			if !strings.Contains(b.Content, "+10.00% step gain") || strings.Contains(b.Content, "vs baseline") {
				t.Fatal(b.Content)
			}
			return
		}
	}
	t.Fatalf("no evidence for second step: %+v", bullets)
}

// Memory holds the gains of campaigns that nobody confirmed. Importing it under another campaign must not teach them.
func TestMemoryImportCannotPromoteACampaignSubmission(t *testing.T) {
	t.Parallel()
	ctx, tmp := t.Context(), t.TempDir()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ms, err := memory.Open(filepath.Join(tmp, "mem"), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()
	const paired = `{"rows":[{"pairs_us":[[100,50],[100,50],[100,50],[100,50]]}],"verdicts":[{"verdict":"GAIN","candidate_mean_us":50,"control_mean_us":100,"mean_reduction_pct":50}]}`
	for id, sub := range map[string]string{
		"scr-2":         "far-s0007", // in the ledger of another machine
		"scr-9":         "",          // one trial of a parameter sweep
		"run-far-s0008": "",          // from before episodes named their submission
		"alone":         "cand-1",    // a standalone run, which vouches for its own re-test
	} {
		family := "tiling"
		if id == "scr-9" {
			family = memory.FamilySweep
		}
		meta := map[string]string{memory.MetaArch: "gfx1100"}
		if sub != "" {
			meta[memory.MetaSubmissionID] = sub
		}
		if _, err := ms.AppendEpisode(memory.EpisodeInput{ID: id, Kind: "experiment", Family: family, Verdict: "GAIN", Summary: "gain " + id,
			ControlSrc: "a", CandidateSrc: "b " + id, PairedJSON: []byte(paired), Metadata: meta}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "default"}); err != nil {
		t.Fatal(err)
	}
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "default"}); err != nil {
		t.Fatal(err)
	}
	edges, err := db.QueryExperienceEdges(ctx, "", "", "gain", 10)
	if err != nil || len(edges) != 1 || edges[0].EvidenceNodeID != "alone" {
		t.Errorf("gain edges %+v err=%v, want only the standalone run", edges, err)
	}
	pairs, err := db.QuerySlowFastPairs(ctx, "", "", "", 10)
	if err != nil || len(pairs) != 1 || pairs[0].AfterSlice != "b alone" {
		t.Errorf("pairs %+v err=%v, want only the standalone run", pairs, err)
	}
}

func writeLedgerSource(t *testing.T, dir, src string) string {
	t.Helper()
	sha := sha256HexBytes([]byte(src))
	if err := os.MkdirAll(filepath.Join(dir, "sources"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sources", sha+".py"), []byte(src), 0644); err != nil {
		t.Fatal(err)
	}
	return sha
}
