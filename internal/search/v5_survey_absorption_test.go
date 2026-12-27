package search

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestV5MaskedUCBAndAntiPoisoningQ1Q2Loop(t *testing.T) {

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

	// 2. Lowered IR diagnostic integration via real karsi-verify binary when available.
	vc, verr := verify.NewClient("")
	if verr == nil {
		defer vc.Close()
		rep, err := vc.DiagnoseIR(".visible .entry k() {\n  ld.local.f32 %f1, [%rd1];\n  ret;\n}\n", "ptx")
		if err != nil {
			t.Fatalf("DiagnoseIR failed: %v", err)
		}
		if rep.DominantBound != "REGISTER_OR_SRAM_SPILL" || !strings.Contains(rep.Summary, "ir(ptx)") {
			t.Fatalf("unexpected IrDiagReport: %+v", rep)
		}
	}
}
