package search

import (
	"context"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestV5MaskedUCBAndAntiPoisoningQ1Q2Loop(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	// 1. Masked-UCB hides memory-saturated families when IOU >= 0.75.
	b := NewBandit()
	b.setHardwareSaturation(0.82, 0.20, 0.75)
	if !b.IsFamilyMasked("load-width") || !b.IsFamilyMasked("pipeline-prefetch") {
		t.Fatalf("expected memory families masked at IOU=0.82")
	}
	if b.IsFamilyMasked("compute-mma") {
		t.Fatalf("did not expect compute-mma masked at MFU=0.20")
	}
	arch := NewArchive(StrategyBeam, 3, 2, 0)
	rec := b.RecommendNext(arch, []int{1}, nil, nil, map[int]float64{1: 100}, []string{"load-width", "compute-mma"})
	if rec.Family != "compute-mma" || !strings.Contains(rec.Rationale, "Masked-UCB") {
		t.Fatalf("expected Masked-UCB to pick compute-mma, got %+v", rec)
	}

	// 2. Q1/Q2 anti-poisoning loop: unverified/poisoned pairs are blocked, verified pairs are recalled in Q2,
	// and failed outcomes decay recalled pair usefulness without crediting undecided verdicts.
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-v5", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.PromoteGain(ctx, store.GainPromotion{
		CampaignID: "c-v5",
		EvidenceID: "e-good",
		PairOnly:   true,
		Pair: store.SlowFastPair{
			BottleneckTag:     "tiling",
			ArchTag:           "sm_89",
			WaveWidth:         32,
			BeforeSlice:       "BLOCK=32",
			AfterSlice:        "BLOCK=128_VERIFIED_Q2",
			Verified:          true,
			MonotoneAllShapes: true,
		},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.AddExperienceEdge(ctx, store.ExperienceEdge{
		CampaignID:     "c-v5",
		BottleneckTag:  "tiling",
		Strategy:       "Q1_FIX_REDUCE_SMEM",
		Outcome:        "loss",
		FailClass:      "compile",
		EvidenceNodeID: "n-v5-pitfall",
	}); err != nil {
		t.Fatal(err)
	}
	// Anti-poisoning: unverified pair must NOT be recalled into Q2/Q1 context.
	if _, err := db.PromoteGain(ctx, store.GainPromotion{
		CampaignID: "c-v5",
		EvidenceID: "e-unverified",
		PairOnly:   true,
		Pair: store.SlowFastPair{
			BottleneckTag:     "tiling",
			ArchTag:           "sm_89",
			WaveWidth:         32,
			BeforeSlice:       "BLOCK=32",
			AfterSlice:        "BLOCK=POISON_UNVERIFIED",
			Verified:          false,
			MonotoneAllShapes: false,
		},
	}); err != nil {
		t.Fatal(err)
	}
	lh := newLongHorizonEngine(ctx, db, "c-v5", "sm_89", 2)
	lh.waveWidth = 32
	q2 := lh.RecallForMode(ctx, "tiling", "q2")
	if !strings.Contains(q2, "BLOCK=128_VERIFIED_Q2") {
		t.Fatalf("expected Q2 recall to surface verified gain pair, got:\n%s", q2)
	}
	if strings.Contains(q2, "BLOCK=POISON_UNVERIFIED") {
		t.Fatalf("anti-poisoning failed: unverified pair leaked into Q2 recall:\n%s", q2)
	}
	q1 := lh.RecallForMode(ctx, "tiling", "q1")
	if !strings.Contains(q1, "Q1_FIX_REDUCE_SMEM") {
		t.Fatalf("expected Q1 recall to surface pitfall/feasibility fix, got:\n%s", q1)
	}
	if strings.Contains(q1, "BLOCK=POISON_UNVERIFIED") {
		t.Fatalf("anti-poisoning failed: unverified pair leaked into Q1 recall:\n%s", q1)
	}

	// 3. Lowered IR diagnostic integration via real karsi-verify binary.
	t.Run("ir_diagnostic_ptx", func(t *testing.T) {
		vc, verr := verify.NewClient("")
		if verr != nil {
			t.Fatalf("karsi-verify binary unavailable: %v", verr)
		}
		defer vc.Close()
		rep, err := vc.DiagnoseIR(".visible .entry k() {\n  ld.local.f32 %f1, [%rd1];\n  ret;\n}\n", "ptx")
		if err != nil {
			t.Fatalf("DiagnoseIR failed: %v", err)
		}
		if rep.DominantBound != "REGISTER_OR_SRAM_SPILL" || !strings.Contains(rep.Summary, "ir(ptx)") {
			t.Fatalf("unexpected IrDiagReport: %+v", rep)
		}
	})
}
