package memory

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestExperienceBundleExportScrubAndIdempotentImport(t *testing.T) {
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
	for _, ex := range dbOnlyBundle.Experiences {
		if strings.Contains(ex.Summary, fakeKey) {
			t.Fatalf("expected secret redacted even when mem==nil, got %+v", ex)
		}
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
