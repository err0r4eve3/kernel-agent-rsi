package datarsi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLedgerPrunedSourceIdentityAndRecovery(t *testing.T) {
	t.Parallel()
	ctx, db, dir := t.Context(), openTestDB(t), t.TempDir()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	base := "  baseline\n"
	body := "pruned\n" + strings.Repeat("x", maxSliceBytes+50) + "\n"
	b := writeLedgerSource(t, dir, base)
	orig := writeLedgerSource(t, dir, "original\n")
	pruned := writeLedgerSource(t, dir, body)
	check(db.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}))
	check(db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: "{}", BaselineSHA256: b}))
	score, _, err := db.ReserveSubmission(ctx, store.Submission{CampaignID: "c", DedupKey: "a", Purpose: "score", ParentID: "root", ParentSHA256: b, SourceSHA256: orig, SourceExt: ".py", Family: "tile"})
	check(err)
	_, err = db.FinishSubmission(ctx, score.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":20,"cases":[{"case":1,"verdict":"GAIN"}]}`})
	check(err)
	check(db.SetSubmissionPrunedSource(ctx, score.ID, pruned))
	conf, _, err := db.ReserveSubmission(ctx, store.Submission{CampaignID: "c", DedupKey: "b", Purpose: store.PurposeConfirm, ParentID: score.ID, SourceSHA256: orig, SourceExt: ".py"})
	check(err)
	winner := score.ID + "-pruned"
	raw, err := json.Marshal(ledgerConfirmResult{Verdict: "CONFIRMED", Champion: winner, PrunedFrom: score.ID, GainPct: 20, SourceSHA: pruned, Evidence: sourceEvidence{Control: b, Candidate: pruned}})
	check(err)
	_, err = db.FinishSubmission(ctx, conf.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(raw)})
	check(err)
	_, err = db.InsertReview(ctx, store.Review{CampaignID: "c", Kind: "claim", TargetID: winner, Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true})
	check(err)
	check(db.UpdateCampaignProgress(ctx, "c", &winner, 0, "closed", new("finished")))
	assertCurated := func(want int) {
		t.Helper()
		_, err := IngestCampaignLedger(ctx, db, dir, IngestOptions{CampaignID: "c"})
		check(err)
		_, err = CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c"})
		check(err)
		pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 20)
		check(err)
		edges, err := db.QueryExperienceEdges(ctx, "c", "", "gain", 20)
		check(err)
		bullets, err := db.ListActivePlaybookBullets(ctx, "c", 20)
		check(err)
		if len(pairs) != want || len(edges) != want || len(bullets) != want {
			t.Fatalf("pairs=%d edges=%d bullets=%d, want %d each", len(pairs), len(edges), len(bullets), want)
		}
		if want > 0 && (pairs[0].BeforeSlice != "baseline" || !strings.HasPrefix(pairs[0].AfterSlice, "pruned")) {
			t.Fatalf("wrong pair %+v", pairs[0])
		}
	}
	path := func(sha string) string { return filepath.Join(dir, "sources", sha+".py") }
	assertCurated(1)
	check(os.WriteFile(path(pruned), []byte(strings.TrimSpace(body)), 0644)) // even though the clipped slice is identical
	assertCurated(0)
	check(os.Remove(path(pruned))) // original still present
	assertCurated(0)
	check(db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: "c", SHA256: pruned, Content: body}))
	check(os.WriteFile(path(pruned), []byte("stale"), 0644))
	assertCurated(1)
	check(os.WriteFile(path(b), []byte("wrong"), 0644))
	check(db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: "c", SHA256: b, Content: "wrong"}))
	assertCurated(0)
}

func TestMemoryBlobSourceMismatch(t *testing.T) {
	t.Parallel()
	ctx, db := t.Context(), openTestDB(t)
	ms, err := memory.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()
	_, err = ms.AppendEpisode(memory.EpisodeInput{ID: "one", Kind: "experiment", Verdict: "GAIN", Summary: "test", ControlSrc: "base\n", CandidateSrc: "fast\n"})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ms.Root, "episodes", "blobs", "one", memory.BlobControlSrc), []byte("base"), 0644); err != nil {
		t.Fatal(err)
	}
	rep, err := IngestMemoryStore(ctx, db, ms, IngestOptions{CampaignID: "c"})
	if err != nil || rep.MaskedCount != 1 {
		t.Fatalf("got %+v err=%v", rep, err)
	}
}
