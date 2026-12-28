package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSettleLockedUpdatesMemoryUsageAndRatchet(t *testing.T) {
	root := t.TempDir()
	memDir := filepath.Join(root, "memory")
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ms.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-attr",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "tiling note anchor",
		Metadata: map[string]string{memory.MetaArch: "sm_89", memory.MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.WriteNote("attr-note", "---\nverified: 2026-12-29\narch: sm_89\nsources:\n  - ep-attr\nsummary: Attributed note\n---\n\n# Attributed Note\nBody.\n", verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	_ = ms.Close()

	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	ctx := context.Background()
	campDir := filepath.Join(root, "c-attr")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfgJSON, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}})
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-attr", Name: "c-attr", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-attr",
		BaselineSHA256: "base-sha",
		ConfigJSON:     string(cfgJSON),
	}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{
		Ledger: &campaign.Ledger{DB: db, ID: "c-attr", Dir: campDir},
		spec:   CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}},
	}
	st := &sessionAttributionState{
		CreditedSHAs:       map[string]bool{},
		QuickTentativeRefs: map[string][]string{},
	}

	// Settle a GAIN submission citing note:attr-note and ep:ep-attr.
	sub1 := store.Submission{
		ID:           "s1",
		CampaignID:   "c-attr",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-gain",
		CasesJSON:    "[1]",
		DedupKey:     "k1",
		EvidenceRefs: []string{"note:attr-note", "ep:ep-attr"},
		ResultJSON:   `{"verdict":"GAIN","gain_vs_baseline_pct":12.0,"gain_vs_parent_pct":12.0}`,
	}
	if _, _, err := db.ReserveSubmission(ctx, sub1); err != nil {
		t.Fatal(err)
	}
	svc.settleLocked(ctx, o, sub1, st, "GAIN", "T2")

	// Settle a harmful COMPILE_ERROR submission citing note:attr-note.
	sub2 := store.Submission{
		ID:           "s2",
		CampaignID:   "c-attr",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-fail",
		CasesJSON:    "[1]",
		DedupKey:     "k2",
		EvidenceRefs: []string{"note:attr-note"},
		ResultJSON:   `{"verdict":"COMPILE_ERROR","stage":"compile"}`,
	}
	if _, _, err := db.ReserveSubmission(ctx, sub2); err != nil {
		t.Fatal(err)
	}
	svc.settleLocked(ctx, o, sub2, st, "COMPILE_ERROR", "compile")

	ms2, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	stats, err := ms2.UsageStats()
	_ = ms2.Close()
	if err != nil {
		t.Fatal(err)
	}
	if stats["note:attr-note"].HelpfulCount != 1 || stats["note:attr-note"].HarmfulCount != 1 {
		t.Fatalf("unexpected usage stats for note:attr-note: %+v", stats["note:attr-note"])
	}
	if stats["ep:ep-attr"].HelpfulCount != 1 {
		t.Fatalf("unexpected usage stats for ep:ep-attr: %+v", stats["ep:ep-attr"])
	}
	poolBytes, err := os.ReadFile(store.RatchetPoolPath(store.RSIDir(root)))
	if err != nil {
		t.Fatalf("expected ratchet_pool.json: %v", err)
	}
	if !strings.Contains(string(poolBytes), `"note:attr-note"`) {
		t.Fatalf("expected note:attr-note in ratchet_pool.json, got %s", poolBytes)
	}

	// Push note:attr-note past DefaultRatchetMinTrials with harmful outcomes to trigger real eviction.
	for i := 3; i <= 20; i++ {
		sf := store.Submission{
			ID:           fmt.Sprintf("s%d", i),
			CampaignID:   "c-attr",
			Purpose:      campaign.PurposeScore,
			State:        store.SubmissionDone,
			SourceSHA256: fmt.Sprintf("sha-fail-%d", i),
			CasesJSON:    "[1]",
			DedupKey:     fmt.Sprintf("k%d", i),
			EvidenceRefs: []string{"note:attr-note"},
			ResultJSON:   `{"verdict":"COMPILE_ERROR","stage":"compile"}`,
		}
		if _, _, err := db.ReserveSubmission(ctx, sf); err != nil {
			t.Fatal(err)
		}
		svc.settleLocked(ctx, o, sf, st, "COMPILE_ERROR", "compile")
	}
	evicted, _ := kb.LoadRatchetFilter(store.RSIDir(root))
	if !evicted["note:attr-note"] {
		t.Fatalf("expected note:attr-note evicted into ratchet_evicted.json, got %+v", evicted)
	}
	ms3, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	afterHits, err := ms3.RecallWithOptions("Attributed note", memory.RecallOptions{Arch: "sm_89", ExcludedIDs: evicted})
	_ = ms3.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range afterHits {
		if h.ID == "attr-note.md" {
			t.Fatalf("evicted note:attr-note still returned after real settleLocked eviction: %+v", afterHits)
		}
	}
}
