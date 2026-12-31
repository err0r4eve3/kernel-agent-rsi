package rsi

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDreamGateRejectsConflictingAndVacuousGuardsThenAdmitsPartitionedNotes(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify unavailable: %v", err)
	}
	defer vc.Close()

	memRoot := filepath.Join(t.TempDir(), "memory")
	st, err := memory.Open(memRoot, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-cg-pos",
		Kind:     "experiment",
		Family:   "cache_cg",
		Verdict:  "GAIN",
		Summary:  "Enable .cg modifier on streaming loads x9z_stream_token",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "rms_norm", memory.MetaConfirmed: "true"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-cg-neg",
		Kind:     "experiment",
		Family:   "cache_cg",
		Verdict:  "REGRESSION",
		Summary:  "Disable .cg modifier on stencil sliding window q7w_stencil_token",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "causal_conv1d"},
	}); err != nil {
		t.Fatal(err)
	}

	cases := []ReplayCase{
		{ID: "c1", Query: "x9z_stream_token", Contains: "x9z_stream_token"},
	}

	// 1. Overlapping opposite-polarity notes on action_key=cache_cg_read must FAIL RunGate with witness.
	conflictStaging := filepath.Join(memRoot, "staging", "run-conflict", "notes")
	if err := os.MkdirAll(conflictStaging, 0o755); err != nil {
		t.Fatal(err)
	}
	notePosUnbounded := `---
verified: 2026-12-31
arch: gfx1100
when_guard: "backend == 'rocm'"
action_key: cache_cg_read
polarity: positive
sources:
  - ep-cg-pos
---

# Streaming .cg (gains=1, fails=0)

## Verified Gains (technique-card)
- [gfx1100] [ep-cg-pos] ` + "`GAIN`" + `: Enable .cg modifier on streaming loads x9z_stream_token
`
	noteNegConv := `---
verified: 2026-12-31
arch: gfx1100
when_guard: "backend == 'rocm' && op_class == 'conv_stencil'"
action_key: cache_cg_read
polarity: negative
sources:
  - ep-cg-neg
---

# Stencil .cg ban (gains=0, fails=1)

## Deterministic Anti-Strategies (anti-strategy)
- [gfx1100] [ep-cg-neg] ` + "`REGRESSION`" + `: Disable .cg modifier on stencil sliding window q7w_stencil_token
`
	if err := os.WriteFile(filepath.Join(conflictStaging, "cg-pos.md"), []byte(notePosUnbounded), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(conflictStaging, "cg-neg.md"), []byte(noteNegConv), 0o644); err != nil {
		t.Fatal(err)
	}

	recConflict, err := RunGate(st, GateConfig{
		RunID:               "run-conflict",
		StagingDir:          filepath.Dir(conflictStaging),
		Cases:               cases,
		RequireNoMemoryFail: true,
		StrictSources:       true,
	})
	if err != nil {
		t.Fatalf("RunGate conflict: %v", err)
	}
	if recConflict.Passed || len(recConflict.GuardConflicts) != 1 {
		t.Fatalf("expected RunGate to reject overlapping opposite-polarity notes with 1 conflict witness, got %+v", recConflict)
	}
	if recConflict.GuardConflicts[0].Witness.Strs["op_class"] != "conv_stencil" {
		t.Fatalf("expected conflict witness op_class=conv_stencil, got %+v", recConflict.GuardConflicts[0])
	}

	// 2. Partitioned notes (adding boundary_guard: "op_class == 'conv_stencil'") resolve conflict, pass Gate, Apply, and read back cleanly across reopen.
	cleanStaging := filepath.Join(memRoot, "staging", "run-clean", "notes")
	if err := os.MkdirAll(cleanStaging, 0o755); err != nil {
		t.Fatal(err)
	}
	notePosPartitioned := strings.Replace(notePosUnbounded, "action_key: cache_cg_read", "boundary_guard: \"op_class == 'conv_stencil'\"\naction_key: cache_cg_read", 1)
	if err := os.WriteFile(filepath.Join(cleanStaging, "cg-pos.md"), []byte(notePosPartitioned), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cleanStaging, "cg-neg.md"), []byte(noteNegConv), 0o644); err != nil {
		t.Fatal(err)
	}

	recClean, err := RunGate(st, GateConfig{
		RunID:               "run-clean",
		StagingDir:          filepath.Dir(cleanStaging),
		Cases:               cases,
		RequireNoMemoryFail: true,
		StrictSources:       true,
	})
	if err != nil {
		t.Fatalf("RunGate clean: %v", err)
	}
	if !recClean.Passed || len(recClean.GuardConflicts) != 0 {
		t.Fatalf("expected partitioned notes to pass RunGate, got %+v", recClean)
	}
	if err := Apply(st, "run-clean"); err != nil {
		t.Fatalf("Apply clean: %v", err)
	}

	stReopen, err := memory.Open(memRoot, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer stReopen.Close()
	convState := verify.ProjectGuardState(verify.GuardProjectionInput{Arch: "gfx1100", TaskOrPath: "causal_conv1d"})
	hits, err := stReopen.RecallWithOptions("modifier", memory.RecallOptions{Arch: "gfx1100", GuardState: &convState, Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range hits {
		if h.Layer == "note" && h.ID == "cg-pos.md" {
			t.Fatalf("expected cg-pos.md excluded on conv_stencil after cross-process reopen, got %+v", hits)
		}
	}

	// 3. EvaluateCandidateCard rejects vacuous and conflicting cards.
	errRatio := 0.001
	spread := 0.4
	goodEv := ExtractedEvidence{
		CorrectnessPass:    true,
		ErrRatio:           &errRatio,
		EngagementVerified: true,
		SpeedupMedian:      1.25,
		SpreadPct:          &spread,
	}
	vacCard := CandidateCard{
		ID:            "vac-card",
		Source:        "kernel_wiki",
		Type:          "technique-card",
		Status:        "validated",
		Arch:          []string{"gfx1100"},
		WhenGuard:     "n_spills >= 512",
		BoundaryGuard: "n_spills >= 256",
		ActionKey:     "ktile",
		Mechanism:     "Dynamic K loop reduces VGPR spill pressure.",
	}
	if res := EvaluateCandidateCard(vacCard, goodEv, HardwareLimits{}); res.Verdict != VerdictReject {
		t.Fatalf("expected vacuous card rejected, got %+v", res)
	}
	conflictCard := CandidateCard{
		ID:        "conf-card",
		Source:    "kernel_wiki",
		Type:      "technique-card",
		Status:    "validated",
		Arch:      []string{"gfx1100"},
		WhenGuard: "arch == 'gfx1100' && n_spills >= 256",
		ActionKey: "static_unroll",
		Mechanism: "Unroll K loop completely.",
	}
	lim := HardwareLimits{
		ExistingGuards: []verify.GuardedActionItem{
			{ID: "anti-unroll", WhenGuard: "arch == 'gfx1100' && n_spills >= 128", ActionKey: "static_unroll", Polarity: "anti-strategy"},
		},
	}
	if res := EvaluateCandidateCard(conflictCard, goodEv, lim); res.Verdict != VerdictReject || len(res.Reasons) == 0 || !strings.Contains(res.Reasons[0], "formal guard conflict") {
		t.Fatalf("expected conflicting card rejected with witness, got %+v", res)
	}
}
