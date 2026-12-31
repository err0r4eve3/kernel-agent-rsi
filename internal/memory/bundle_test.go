package memory

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestExperienceBundleExportScrubAndIdempotentImport(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	srcRoot := filepath.Join(t.TempDir(), "src-mem")
	srcMem, err := Open(srcRoot, nil)
	if err != nil {
		t.Fatalf("Open srcMem: %v", err)
	}
	defer srcMem.Close()

	srcDB, err := store.Open(filepath.Join(t.TempDir(), "src.db"))
	if err != nil {
		t.Fatalf("Open srcDB: %v", err)
	}
	defer srcDB.Close()

	fakeMacHome := "/" + "Users" + "/alice"
	fakeLinuxHome := "/" + "home" + "/bob"
	fakeKey := "sk-" + "1234567890abcdefghijklmnop"

	if _, err := srcMem.AppendEpisode(EpisodeInput{
		ID:      "ep-gain-1",
		Kind:    "experiment",
		Family:  "row_single_wave",
		Verdict: "GAIN",
		Summary: "Optimized kernel at " + fakeMacHome + "/secret-proj/kernel.py with " + fakeKey,
		Metadata: map[string]string{
			"arch": "gfx1100",
			"path": fakeLinuxHome + "/work/run",
		},
	}); err != nil {
		t.Fatalf("AppendEpisode gain: %v", err)
	}
	if _, err := srcMem.AppendEpisode(EpisodeInput{
		ID:       "ep-void-1",
		Kind:     "experiment",
		Verdict:  "VOID",
		Summary:  "Tampered run should not export",
		Metadata: map[string]string{"arch": "gfx1100"},
	}); err != nil {
		t.Fatalf("AppendEpisode void: %v", err)
	}

	if err := srcDB.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
		Action:  "add",
		ID:      "pb-wave32",
		Scope:   "global",
		Section: "reduction",
		Content: "Keep E<=256 reduction 1D single-wave from " + fakeMacHome + "/notes.md",
	}}); err != nil {
		t.Fatalf("ApplyPlaybookDeltas: %v", err)
	}
	if _, err := srcDB.PromoteGain(ctx, store.GainPromotion{CampaignID: "camp-1", EvidenceID: "e1", PairOnly: true, Pair: store.SlowFastPair{
		BottleneckTag:     "lds_barrier",
		ArchTag:           "gfx1100",
		BeforeSlice:       "tl.zeros([4, 256])",
		AfterSlice:        "tl.zeros([256])",
		SOLDelta:          15.0,
		SpeedupPct:        28.5,
		Verified:          true,
		MonotoneAllShapes: true,
	}}); err != nil {
		t.Fatalf("PromoteGain: %v", err)
	}
	if err := srcDB.PutExperience(ctx, store.ExperienceEntry{
		ID:      "exp-1",
		Title:   "Pre-exp Top-K",
		Summary: "Select top-k on raw fp32 logits before exp2 (" + fakeMacHome + "/exp)",
		Tags:    "moe,topk",
	}); err != nil {
		t.Fatalf("PutExperience: %v", err)
	}

	bundle, err := ExportExperienceBundle(ctx, srcMem, srcDB, BundleOptions{ArchFilter: "gfx1100"})
	if err != nil {
		t.Fatalf("ExportExperienceBundle: %v", err)
	}
	if len(bundle.Episodes) != 1 || bundle.Episodes[0].ID != "ep-gain-1" {
		t.Fatalf("expected only verified GAIN episode exported, got %+v", bundle.Episodes)
	}
	if strings.Contains(bundle.Episodes[0].Summary, fakeMacHome) ||
		strings.Contains(bundle.Episodes[0].Summary, fakeKey) ||
		strings.Contains(bundle.Episodes[0].Metadata["path"], fakeLinuxHome) ||
		strings.Contains(bundle.PlaybookBullets[0].Content, fakeMacHome) ||
		strings.Contains(bundle.Experiences[0].Summary, fakeMacHome) {
		t.Fatalf("home paths or secrets leaked into portable bundle: %+v", bundle)
	}
	// Direct nil-Store DB-only export must still enforce Rust secret redaction (fail-closed).
	if err := srcDB.PutExperience(ctx, store.ExperienceEntry{
		ID:      "exp-secret",
		Title:   "Token test",
		Summary: "Leaked key " + fakeKey + " in sqlite row",
	}); err != nil {
		t.Fatalf("PutExperience secret: %v", err)
	}
	dbOnlyBundle, err := ExportExperienceBundle(ctx, nil, srcDB, BundleOptions{})
	if err != nil {
		t.Fatalf("ExportExperienceBundle(nil mem): %v", err)
	}
	sawSecretRow := false
	for _, ex := range dbOnlyBundle.Experiences {
		if strings.Contains(ex.Summary, fakeKey) {
			t.Fatalf("expected secret redacted even when mem==nil, got %+v", ex)
		}
		if ex.ID == "exp-secret" {
			sawSecretRow = true
			if !strings.Contains(ex.Summary, "Leaked key") || !strings.Contains(ex.Summary, "in sqlite row") {
				t.Fatalf("expected non-secret context preserved on exp-secret, got %+v", ex)
			}
		}
	}
	if !sawSecretRow {
		t.Fatalf("expected exp-secret present in DB-only export, got %+v", dbOnlyBundle.Experiences)
	}

	dstMem, err := Open(filepath.Join(t.TempDir(), "dst-mem"), srcMem.Verifier)
	if err != nil {
		t.Fatalf("Open dstMem: %v", err)
	}
	defer dstMem.Close()
	dstDB, err := store.Open(filepath.Join(t.TempDir(), "dst.db"))
	if err != nil {
		t.Fatalf("Open dstDB: %v", err)
	}
	defer dstDB.Close()

	rep1, err := ImportExperienceBundle(ctx, dstMem, dstDB, bundle)
	if err != nil {
		t.Fatalf("ImportExperienceBundle 1: %v", err)
	}
	if rep1.ImportedEpisodes != 1 || rep1.ImportedBullets != 1 || rep1.ImportedPairs != 1 || rep1.ImportedExperiences != 1 {
		t.Fatalf("unexpected first import report: %+v", rep1)
	}

	// Second import must deduplicate episodes and slow-fast pairs idempotently.
	rep2, err := ImportExperienceBundle(ctx, dstMem, dstDB, bundle)
	if err != nil {
		t.Fatalf("ImportExperienceBundle 2: %v", err)
	}
	if rep2.ImportedEpisodes != 0 || rep2.SkippedEpisodes != 1 || rep2.ImportedPairs != 0 || rep2.SkippedPairs != 1 {
		t.Fatalf("expected idempotent second import, got %+v", rep2)
	}

	// Tampered bundle must fail SHA-256 verification.
	tampered := bundle
	tampered.Episodes = append([]bundleEpisode(nil), bundle.Episodes...)
	tampered.Episodes[0].Summary = "forged"
	if _, err := ImportExperienceBundle(ctx, dstMem, dstDB, tampered); err == nil {
		t.Fatalf("expected tampered bundle SHA-256 error")
	}
}

func openBundleDB(t *testing.T) *store.DB {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func TestBundlePreservesGainSourcesAndRevocations(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	src, dst := openBundleDB(t), openBundleDB(t)
	if err := src.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := src.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := src.ReserveSubmission(ctx, store.Submission{CampaignID: "c", DedupKey: "confirm", Purpose: store.PurposeConfirm, SourceSHA256: "s", SourceExt: ".c"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := src.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"verdict":"CONFIRMED","champion":"e1"}`}); err != nil {
		t.Fatal(err)
	}
	champ, reason := "e1", "done"
	if err := src.UpdateCampaignProgress(ctx, "c", &champ, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	review := func(verdict string) {
		t.Helper()
		if _, err := src.InsertReview(ctx, store.Review{CampaignID: "c", TargetID: champ, Kind: "claim", Reviewer: store.ReviewerCloseGate, Passed: verdict == "CONFIRMED", Verdict: verdict}); err != nil {
			t.Fatal(err)
		}
	}
	review("CONFIRMED")
	for _, id := range []string{"e1", "e2"} {
		g := store.GainPromotion{CampaignID: "c", EvidenceID: id, Strategy: "fusion", SkipPair: id == "e2",
			Pair: store.SlowFastPair{BottleneckTag: "memory", ArchTag: "gfx1100", BeforeSlice: "slow", AfterSlice: "fast", Verified: true, MonotoneAllShapes: true, SpeedupPct: 22},
			Bullets: []store.PlaybookDelta{
				{Scope: "global", Section: "win", Content: "shared"},
				{Scope: "c", Section: "win", Content: "shared"},
				{Scope: "c", Section: "verified-evidence", Content: "ref " + id},
			},
		}
		if res, err := src.PromoteGain(ctx, g); err != nil || !res.Promoted {
			t.Fatal(res, err)
		}
	}
	global, err := ExportExperienceBundle(ctx, nil, src, BundleOptions{})
	if err != nil {
		t.Fatal(err)
	}
	scoped, err := ExportExperienceBundle(ctx, nil, src, BundleOptions{Scope: "c"})
	if err != nil {
		t.Fatal(err)
	}
	if len(scoped.PlaybookBullets) != 4 || len(scoped.SlowFastPairs) != 1 || len(scoped.SlowFastPairs[0].Sources) != 2 {
		t.Fatalf("unexpected export: %+v", scoped)
	}
	check := func(db *store.DB, want int) {
		t.Helper()
		b, err := db.ListActivePlaybookBullets(ctx, "global", 20)
		if err != nil || len(b) != min(want, 1) || want > 0 && b[0].HelpfulCount != want {
			t.Fatalf("want %d active supporters, got %+v, %v", want, b, err)
		}
		local, err := db.ListActivePlaybookBullets(ctx, "c", 20)
		if err != nil || len(local) != want+2*min(want, 1) {
			t.Fatalf("want %d local references and both wins if supported, got %+v, %v", want, local, err)
		}
		pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 20)
		if err != nil || len(pairs) != min(want, 1) {
			t.Fatalf("unexpected pairs %+v, %v", pairs, err)
		}
		var count int
		if err := db.Raw().QueryRow(`SELECT COUNT(*) FROM experience_provenance WHERE revoked_at='' AND kind IN ('pair','bullet')`).Scan(&count); err != nil || count != 4*want {
			t.Fatalf("unexpected active provenance %d, %v", count, err)
		}
	}
	for _, db := range []*store.DB{src, dst} {
		for _, b := range []ExperienceBundle{global, scoped, scoped} {
			if _, err := ImportExperienceBundle(ctx, nil, db, b); err != nil {
				t.Fatal(err)
			}
		}
		check(db, 2)
	}
	review("NOT_SUPPORTED")
	check(src, 0)
	for i, id := range []string{"e1", "e2"} {
		if err := dst.RevokeGains(ctx, "c", []store.StaleGain{{EvidenceID: id}}); err != nil {
			t.Fatal(err)
		}
		if _, err := ImportExperienceBundle(ctx, nil, dst, scoped); err != nil {
			t.Fatal(err)
		}
		check(dst, 1-i)
	}
}

func TestBundleSkipsUnsourcedPositivesAndRollsBackOnError(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db := openBundleDB(t)
	mem, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	b := ExperienceBundle{Schema: ExperienceBundleSchema,
		PlaybookBullets: []bundleBullet{
			{Section: "win", Scope: "global", Content: "old positive"},
			{Section: "verified-evidence", Scope: "c", Content: "old evidence"},
		},
		SlowFastPairs: []bundlePair{{CampaignID: "c", BottleneckTag: "memory", MonotoneAllShapes: true}},
	}
	merge := func() (BundleImportReport, error) {
		t.Helper()
		b.SHA256, err = computeBundleHash(b)
		if err != nil {
			t.Fatal(err)
		}
		return ImportExperienceBundle(ctx, mem, db, b)
	}
	if rep, err := merge(); err != nil || rep.SkippedPairs != 1 || rep.SkippedBullets != 2 {
		t.Fatalf("legacy %+v, %v", rep, err)
	}
	if _, err := mem.AppendEpisode(EpisodeInput{ID: "existing", Summary: "keep"}); err != nil {
		t.Fatal(err)
	}
	b.PlaybookBullets[0].Sources = []store.GainSource{{CampaignID: "c", EvidenceID: "e1"}}
	b.Episodes = []bundleEpisode{{ID: "first", Diff: "change"}, {ID: "second", Trace: "trace"}}
	assertEmpty := func() {
		t.Helper()
		if eps, err := mem.ListEpisodes(); err != nil || len(eps) != 1 || eps[0].ID != "existing" {
			t.Fatalf("partial episodes %+v, %v", eps, err)
		}
		for _, table := range []string{"experience_provenance", "playbook_bullets", "slow_fast_pairs"} {
			var n int
			if err := db.Raw().QueryRow("SELECT COUNT(*) FROM " + table).Scan(&n); err != nil || n != 0 {
				t.Fatalf("partial write %s=%d, %v", table, n, err)
			}
		}
	}
	b.SlowFastPairs[0].Sources = b.PlaybookBullets[0].Sources
	b.SlowFastPairs[0].BottleneckTag = ""
	if _, err := merge(); err == nil {
		t.Fatal("missing bottleneck accepted")
	}
	assertEmpty()
	b.SlowFastPairs[0].BottleneckTag = "memory"
	if err := os.Mkdir(mem.blobsDir("second"), 0755); err != nil {
		t.Fatal(err)
	}
	if _, err := merge(); err == nil {
		t.Fatal("preexisting blob directory overwritten")
	}
	assertEmpty()
	if err := os.Remove(mem.blobsDir("second")); err != nil {
		t.Fatal(err)
	}
	if rep, err := merge(); err != nil || rep.ImportedEpisodes != 2 || rep.ImportedPairs != 1 || rep.ImportedBullets != 1 {
		t.Fatalf("retry %+v %v", rep, err)
	}
}

func TestBundlePreservesPairedJSONForPerCaseCoverageAndMixedEffects(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	src, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	pairedMixed := []byte(`{"rows":[],"verdicts":[{"case":7,"verdict":"GAIN"},{"case":8,"verdict":"REGRESSION"}]}`)
	if _, err := src.AppendEpisode(EpisodeInput{
		ID:         "ep-mix-bundle",
		Kind:       "experiment",
		Cases:      []string{"7", "8"},
		Family:     "tile-reuse",
		Verdict:    "GAIN",
		Summary:    "mixed across shapes",
		PairedJSON: pairedMixed,
	}); err != nil {
		t.Fatal(err)
	}
	bundle, err := ExportExperienceBundle(ctx, src, nil, BundleOptions{})
	if err != nil {
		t.Fatalf("ExportExperienceBundle: %v", err)
	}
	if len(bundle.Episodes) != 1 || bundle.Episodes[0].PairedJSON == "" {
		t.Fatalf("expected paired_json exported in bundle episode, got %+v", bundle.Episodes)
	}
	dst, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer dst.Close()
	rep, err := ImportExperienceBundle(ctx, dst, nil, bundle)
	if err != nil || rep.ImportedEpisodes != 1 {
		t.Fatalf("ImportExperienceBundle: %+v err=%v", rep, err)
	}
	mixed, err := dst.FindMixedEffects()
	if err != nil {
		t.Fatal(err)
	}
	if len(mixed) != 1 || mixed[0].EpisodeID != "ep-mix-bundle" {
		t.Fatalf("expected FindMixedEffects to recover ep-mix-bundle after import, got %+v", mixed)
	}
	closed, err := dst.ClosedIndex(ClosedIndexOptions{ClosedOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	if closed.Matrix["tile-reuse"]["8"] != "CLOSED_REFUTED" {
		t.Fatalf("expected case 8 CLOSED_REFUTED in imported store, got %+v", closed.Matrix)
	}
}

// An export with missing rows looks like a small ledger, so it must hold every row.
func TestBundleHoldsEveryRow(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db := openBundleDB(t)
	const rows = 230
	for i := range rows {
		if err := db.PutExperience(ctx, store.ExperienceEntry{ID: fmt.Sprintf("exp-%03d", i), Title: "t", Summary: "s"}); err != nil {
			t.Fatal(err)
		}
	}
	deltas := make([]store.PlaybookDelta, rows)
	for i := range deltas {
		deltas[i] = store.PlaybookDelta{Action: "add", Scope: "global", Section: "pitfall", Content: fmt.Sprintf("pitfall number %d", i)}
	}
	if err := db.ApplyPlaybookDeltas(ctx, deltas); err != nil {
		t.Fatal(err)
	}
	b, err := ExportExperienceBundle(ctx, nil, db, BundleOptions{})
	if err != nil || len(b.Experiences) != rows || len(b.PlaybookBullets) != rows {
		t.Fatalf("want %d rows of each table, got %d experiences and %d bullets (err %v)", rows, len(b.Experiences), len(b.PlaybookBullets), err)
	}
}
