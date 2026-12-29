package rsi

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestVaGDreamExcludesProvisionalVoidAndControlOnlyEpisodes(t *testing.T) {
	eps := []memory.Episode{
		{ID: "ep-verified", Family: "tile-size", Verdict: "GAIN", Summary: "verified 1.4x speedup", Metadata: map[string]string{"arch": "gfx1100"}},
		{ID: "ep-prov-verdict", Family: "tile-size", Verdict: "PROVISIONAL", Summary: "unverified draft", Metadata: map[string]string{"arch": "gfx1100"}},
		{ID: "ep-void", Family: "tile-size", Verdict: "VOID", Summary: "voided run", Metadata: map[string]string{"arch": "gfx1100"}},
		{ID: "ep-staged-meta", Family: "tile-size", Verdict: "GAIN", Summary: "staged poison candidate", Metadata: map[string]string{"arch": "gfx1100", "gate_status": "staged"}},
		{ID: "ep-ctrl-meta", Family: "tile-size", Verdict: "GAIN", Summary: "control meta", Metadata: map[string]string{"arch": "gfx1100", "status": "control_only"}},
		{ID: "ep-control", Family: "tile-size", Verdict: "CONTROL_ONLY", Summary: "control baseline", Metadata: map[string]string{"arch": "gfx1100"}},
	}
	notes, err := DeterministicSynthesizer(eps, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(notes) != 1 {
		t.Fatalf("want 1 note, got %d", len(notes))
	}
	body := notes[0].Content
	if !strings.Contains(body, "ep-verified") {
		t.Errorf("verified episode missing from note:\n%s", body)
	}
	for _, banned := range []string{"ep-prov-verdict", "ep-void", "ep-staged-meta", "ep-ctrl-meta", "ep-control"} {
		if strings.Contains(body, banned) {
			t.Errorf("VaG leak: ineligible episode %q entered L1 note:\n%s", banned, body)
		}
	}
	cases := BuildAutoReplayCases(eps)
	if len(cases) != 1 {
		t.Fatalf("expected exactly 1 eligible auto replay case (ep-verified), got %+v", cases)
	}
	sawVerified := false
	for _, c := range cases {
		if strings.Contains(c.ID, "ep-verified") || c.Contains == "ep-verified" {
			sawVerified = true
		}
		for _, banned := range []string{"staged", "prov", "void", "control", "ctrl"} {
			if strings.Contains(c.ID, banned) || strings.Contains(c.Contains, banned) {
				t.Errorf("ineligible episode entered auto replay cases: %+v", c)
			}
		}
	}
	if !sawVerified {
		t.Fatalf("expected ep-verified in auto replay cases, got %+v", cases)
	}
}

func TestRatchetEvictDualLeversDuplicateIDsAndRunGateIntegration(t *testing.T) {
	if lim := MaxJudgeFalsePositiveRate(0.10); math.Abs(lim-0.45) > 1e-9 {
		t.Fatalf("MaxJudgeFalsePositiveRate(0.10) = %v, want 0.45", lim)
	}
	if _, _, err := RatchetEvict(nil, RatchetConfig{EvictMargin: 0.10}, 0.45); err == nil {
		t.Fatal("expected RatchetEvict to reject uncalibrated judge at curator dead-region boundary 0.45")
	}

	items := []RatchetItem{
		{ID: "good-veteran", Trials: 30, Passes: 24, LastUpdated: "2026-12-24"},    // c = +0.60
		{ID: "good-veteran", Trials: 30, Passes: 24, LastUpdated: "2026-12-24"},    // duplicate ID -> evicted
		{ID: "harmful-veteran", Trials: 25, Passes: 10, LastUpdated: "2026-12-24"}, // c = -0.20 <= -0.10 -> evict
		{ID: "undersampled-new", Trials: 5, Passes: 1, LastUpdated: "2026-12-24"},  // Trials < 20 -> protected from margin evict (c = -0.60)
		{ID: "mediocre-older", Trials: 20, Passes: 10, LastUpdated: "2026-12-20"},  // c = 0.00
		{ID: "strong-newer", Trials: 20, Passes: 16, LastUpdated: "2026-12-24"},    // c = +0.60
	}
	kept, evicted, err := RatchetEvict(items, RatchetConfig{Capacity: 3, MinTrials: 20, EvictMargin: 0.10}, 0.10)
	if err != nil {
		t.Fatal(err)
	}
	if len(kept) != 3 || len(evicted) != 3 {
		t.Fatalf("kept=%+v evicted=%+v", kept, evicted)
	}
	keptIDs := map[string]int{}
	for _, k := range kept {
		keptIDs[k.ID]++
	}
	if keptIDs["good-veteran"] != 1 || keptIDs["strong-newer"] != 1 || keptIDs["mediocre-older"] != 1 {
		t.Errorf("expected deduplicated top-3 contributors kept, got %+v", kept)
	}

	// Verify RunGate rejects uncalibrated judge FPR in production path.
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	_, _ = st.AppendEpisode(memory.EpisodeInput{ID: "ep-1", Family: "vec", Verdict: "GAIN", Summary: "vec4 win"})
	stageDir := filepath.Join(t.TempDir(), "stage")
	_ = os.MkdirAll(filepath.Join(stageDir, "notes"), 0o755)
	_ = os.WriteFile(filepath.Join(stageDir, "notes", "n1.md"), []byte("---\nverified: 2026-12-24\nsources:\n  - ep-1\n---\n# Note\nvec4 win\n"), 0o644)
	rec, err := RunGate(st, GateConfig{
		RunID:                  "ratchet-bad-judge",
		StagingDir:             stageDir,
		Ratchet:                RatchetConfig{Capacity: 4, MinTrials: 20, EvictMargin: 0.10},
		JudgeFalsePositiveRate: 0.46,
	})
	if err != nil {
		t.Fatal(err)
	}
	if rec.Passed || !strings.Contains(strings.Join(rec.Reasons, " "), "curator dead-region") {
		t.Fatalf("expected RunGate to fail on uncalibrated judge FPR, got %+v", rec)
	}
}

func TestRatchetEvictPropagatesThroughRunGateApplyAndRollback(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	_, _ = st.AppendEpisode(memory.EpisodeInput{ID: "ep-live", Family: "vec", Verdict: "GAIN", Summary: "vectorized load"})

	noteDoc := func(title, token string) string {
		return "---\nverified: 2026-12-24\nsources:\n  - ep-live\n---\n# " + title + "\n" + token + "\n"
	}
	if _, err := st.WriteNote("old-harmful", noteDoc("Harmful", "poison_legacy_token"), verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.WriteNote("old-good", noteDoc("Good", "trusted_legacy_token"), verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}

	stageDir := filepath.Join(t.TempDir(), "stage")
	_ = os.MkdirAll(filepath.Join(stageDir, "notes"), 0o755)
	_ = os.WriteFile(filepath.Join(stageDir, "notes", "new-strong.md"), []byte(noteDoc("Strong", "fresh_strong_token")), 0o644)
	_ = os.WriteFile(filepath.Join(stageDir, "notes", "new-overflow.md"), []byte(noteDoc("Overflow", "dropped_overflow_token")), 0o644)

	rec, err := RunGate(st, GateConfig{
		RunID:      "ratchet-apply-evict",
		StagingDir: stageDir,
		Cases:      []ReplayCase{{ID: "c-live", Query: "vectorized load", Contains: "ep-live"}},
		Ratchet:    RatchetConfig{Capacity: 2, MinTrials: 20, EvictMargin: 0.10},
		RatchetItems: []RatchetItem{
			{ID: "old-harmful", Trials: 25, Passes: 5, LastUpdated: "2026-12-20"},   // c = -0.60 -> negative margin evict
			{ID: "old-good", Trials: 25, Passes: 20, LastUpdated: "2026-12-22"},     // c = +0.60 -> keep
			{ID: "new-strong", Trials: 25, Passes: 22, LastUpdated: "2026-12-24"},   // c = +0.76 -> keep
			{ID: "new-overflow", Trials: 25, Passes: 14, LastUpdated: "2026-12-24"}, // c = +0.12 -> capacity overflow evict
		},
		JudgeFalsePositiveRate: 0.10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !rec.Passed {
		t.Fatalf("RunGate failed unexpectedly: %+v", rec)
	}
	if err := Apply(st, rec.RunID); err != nil {
		t.Fatalf("Apply: %v", err)
	}

	names, _, err := st.ListNotes()
	if err != nil {
		t.Fatal(err)
	}
	got := strings.Join(names, ",")
	if got != "new-strong.md,old-good.md" {
		t.Fatalf("live notes after Apply = %q, want %q", got, "new-strong.md,old-good.md")
	}
	if hits, _ := st.Recall("poison_legacy_token", 5); len(hits) != 0 {
		t.Errorf("evicted live note remained recallable after Apply: %+v", hits)
	}

	if err := Rollback(st, rec.RunID); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	namesAfterRollback, _, err := st.ListNotes()
	if err != nil {
		t.Fatal(err)
	}
	if gotRB := strings.Join(namesAfterRollback, ","); gotRB != "old-good.md,old-harmful.md" {
		t.Fatalf("live notes after Rollback = %q, want %q", gotRB, "old-good.md,old-harmful.md")
	}
}
