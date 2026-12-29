package rsi

import (
	"fmt"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDeterministicSynthesizerParentInheritanceAndConditionalRules(t *testing.T) {
	// Generation P1: two cross-operator structural priors + one matmul prior.
	p1Episodes := []memory.Episode{
		{
			ID:       "ep-argmax-vec",
			Family:   "row_vector_group",
			Verdict:  "GAIN",
			Summary:  "Group contiguous rows into 128-bit vector packets with tail mask (+18%)",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
		{
			ID:       "ep-segsum-scan",
			Family:   "layout_preprocess",
			Verdict:  "REGRESSION",
			Summary:  "Two-pass metadata scan + extra launch added 14us overhead (-9%)",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
		{
			ID:       "ep-matmul-v1",
			Family:   "quant_matmul_tile",
			Verdict:  "GAIN",
			Summary:  "Keep unpacked scale panel resident across row subtiles (+12%)",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
	}
	p1Notes, err := DeterministicSynthesizer(p1Episodes, nil)
	if err != nil {
		t.Fatalf("P1 DeterministicSynthesizer: %v", err)
	}
	if len(p1Notes) != 3 {
		t.Fatalf("expected 3 P1 notes, got %d", len(p1Notes))
	}
	liveNotes := make(map[string]string, len(p1Notes))
	for _, n := range p1Notes {
		liveNotes[n.Slug+".md"] = n.Content
		for _, slot := range []string{"`PROPOSAL`:", "`DIAGNOSIS`:", "`SWITCHING`:"} {
			if !strings.Contains(n.Content, slot) {
				t.Fatalf("P1 note %s missing conditional rule slot %s:\n%s", n.Slug, slot, n.Content)
			}
		}
	}

	// Generation P2 incremental update: ONLY narrow quant_matmul_tile episodes arrive.
	// Root rewrite (liveNotes=nil) loses row_vector_group and layout_preprocess priors;
	// Parent inheritance (liveNotes=P1) retains untouched cross-operator priors AND merges quant_matmul_tile!
	p2NewBatch := []memory.Episode{
		{
			ID:       "ep-matmul-v2",
			Family:   "quant_matmul_tile",
			Verdict:  "COMPILE_ERROR",
			Summary:  "Mismatched host grid and wave32 block stride",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
		{
			ID:       "ep-matmul-v3",
			Family:   "quant_matmul_tile",
			Verdict:  "GAIN",
			Summary:  "Per-tile producer-consumer notify cut epilogue stall (+21%)",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
		// Voided/provisional episode must be excluded and revoke any matching parent reference.
		{
			ID:       "ep-matmul-void",
			Family:   "quant_matmul_tile",
			Verdict:  "PROVISIONAL",
			Summary:  "Unconfirmed draft",
			Metadata: map[string]string{"arch": "gfx1100"},
		},
	}

	rootRewrite, err := DeterministicSynthesizer(p2NewBatch, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(rootRewrite) != 1 {
		t.Fatalf("expected root rewrite to narrow to 1 family, got %d", len(rootRewrite))
	}

	inherited, err := DeterministicSynthesizer(p2NewBatch, liveNotes)
	if err != nil {
		t.Fatal(err)
	}
	if len(inherited) != 3 {
		t.Fatalf("expected parent inheritance to preserve all 3 families, got %d", len(inherited))
	}

	bySlug := make(map[string]string, len(inherited))
	for _, n := range inherited {
		bySlug[n.Slug] = n.Content
	}
	if !strings.Contains(bySlug["family-gfx1100-row_vector_group"], "ep-argmax-vec") {
		t.Fatalf("expected untouched cross-operator prior preserved, got:\n%s", bySlug["family-gfx1100-row_vector_group"])
	}
	mergedMatmul := bySlug["family-gfx1100-quant_matmul_tile"]
	for _, want := range []string{"ep-matmul-v3", "ep-matmul-v2", "ep-matmul-v1", "`PROPOSAL`:", "`DIAGNOSIS`:", "`SWITCHING`:"} {
		if !strings.Contains(mergedMatmul, want) {
			t.Fatalf("merged quant_matmul_tile note missing %q:\n%s", want, mergedMatmul)
		}
	}
	if strings.Contains(mergedMatmul, "ep-matmul-void") {
		t.Fatalf("provisional episode leaked into merged note:\n%s", mergedMatmul)
	}

	// Verify 24 KB total serialization budget cap across oversized multi-generation liveNotes.
	hugeLive := make(map[string]string)
	for i := 0; i < 20; i++ {
		slug := fmt.Sprintf("family-gfx1100-prior_%02d.md", i)
		body := fmt.Sprintf("---\nverified: 2026-12-25\nsources:\n  - ep-p-%02d\n---\n\n# Family: prior_%02d\n## Verified Gains (technique-card)\n", i, i)
		for j := 0; j < 25; j++ {
			body += fmt.Sprintf("- [gfx1100] [ep-p-%02d-%02d] `GAIN`: %s\n", i, j, strings.Repeat("vectorized_residency_prior ", 4))
		}
		hugeLive[slug] = body
	}
	capped, err := DeterministicSynthesizer(p2NewBatch, hugeLive)
	if err != nil {
		t.Fatal(err)
	}
	totalBytes := 0
	sawFreshMatmul := false
	for _, n := range capped {
		totalBytes += len(n.Content)
		if n.Slug == "family-gfx1100-quant_matmul_tile" && strings.Contains(n.Content, "ep-matmul-v3") {
			sawFreshMatmul = true
		}
	}
	if len(capped) == 0 || totalBytes == 0 {
		t.Fatalf("expected non-empty budgeted policy output, got notes=%d bytes=%d", len(capped), totalBytes)
	}
	if !sawFreshMatmul {
		t.Fatalf("expected fresh batch family quant_matmul_tile preserved under 24KB budget, got %d notes", len(capped))
	}
	if totalBytes > maxDreamTotalBytes {
		t.Fatalf("expected total policy bytes <= %d, got %d", maxDreamTotalBytes, totalBytes)
	}

	// Verify end-to-end Dream + RunGate(StrictSources: true) passes Rust memlint with inherited notes.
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
	for _, ep := range append(p1Episodes, p2NewBatch[:2]...) {
		if _, err := st.AppendEpisode(memory.EpisodeInput{
			ID: ep.ID, Family: ep.Family, Verdict: ep.Verdict, Summary: ep.Summary, Metadata: ep.Metadata,
		}); err != nil {
			t.Fatal(err)
		}
	}
	d1, err := Dream(st, "gen-p1", DeterministicSynthesizer)
	if err != nil {
		t.Fatal(err)
	}
	rec1, err := RunGate(st, GateConfig{
		RunID:         "gen-p1",
		StagingDir:    d1.StagingDir,
		Cases:         BuildAutoReplayCases(p1Episodes),
		StrictSources: true,
	})
	if err != nil || !rec1.Passed {
		t.Fatalf("expected gen-p1 StrictSources gate pass, got %+v err=%v", rec1, err)
	}
	if err := Apply(st, "gen-p1"); err != nil {
		t.Fatalf("Apply gen-p1: %v", err)
	}
	// Append one new episode and run gen-p2 Dream inheriting live store notes!
	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID: "ep-depthwise-dma", Family: "depthwise_conv", Verdict: "GAIN",
		Summary: "Row-aligned local output + multirow DMA (+52%)", Metadata: map[string]string{"arch": "gfx1100"},
	}); err != nil {
		t.Fatal(err)
	}
	d2, err := Dream(st, "gen-p2", DeterministicSynthesizer)
	if err != nil {
		t.Fatal(err)
	}
	rec2, err := RunGate(st, GateConfig{
		RunID:         "gen-p2",
		StagingDir:    d2.StagingDir,
		Cases:         []ReplayCase{{ID: "c-dw", Query: "gfx1100 depthwise_conv GAIN", Contains: "ep-depthwise-dma"}},
		StrictSources: true,
	})
	if err != nil || !rec2.Passed {
		t.Fatalf("expected gen-p2 inherited StrictSources gate pass, got %+v err=%v", rec2, err)
	}
}
