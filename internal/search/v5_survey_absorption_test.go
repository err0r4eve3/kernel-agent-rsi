package search

import (
	"context"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestV5MaskedUCBAndAntiPoisoningQ1Q2Loop(t *testing.T) {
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

	// 2. longHorizonEngine blocks non-monotone and >10x anomaly candidates, recalls Q1/Q2,
	//    and auto-deactivates recalled pairs after 3 consecutive failures.
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	lh := newLongHorizonEngine(ctx, db, "camp-v5", "metax", 2)
	lh.waveWidth = 64
	sum := &OptimizeSummary{}

	// Non-monotone across shapes -> rejected.
	lh.Observe(ctx, Candidate{
		ID: "c-nonmono", ParentID: "root", Family: "tiling-smem",
		Valid: true, SpeedupPct: 12.0,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "REGRESSION"},
	}, "old", "new", "", nil, sum)

	// >10x anomaly audit -> rejected.
	lh.Observe(ctx, Candidate{
		ID: "c-anom", ParentID: "root", Family: "tiling-smem",
		Valid: true, SpeedupPct: 92.0, AnomalyAudit: true,
		CaseVerdicts: map[int]string{1: "GAIN"},
	}, "old", "new", "", nil, sum)

	if sum.Telemetry.SlowFastPairsSaved != 0 {
		t.Fatalf("expected 0 pairs admitted for non-monotone & anomaly candidates, got %d", sum.Telemetry.SlowFastPairsSaved)
	}

	// Clean dual-gate candidate -> admitted.
	lh.Observe(ctx, Candidate{
		ID: "c-good", ParentID: "root", Family: "tiling-smem",
		Valid: true, SpeedupPct: 15.0, LibEffPct: 118.0, RooflineRho: 0.55,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "GAIN"},
	}, "slow_line", "fast_line", "", nil, sum)
	if sum.Telemetry.SlowFastPairsSaved != 1 {
		t.Fatalf("expected 1 admitted pair, got %d", sum.Telemetry.SlowFastPairsSaved)
	}

	// Recall in Q1 mode, then simulate 3 consecutive failures -> auto-deactivated.
	for i := 0; i < 3; i++ {
		hint := lh.RecallForMode(ctx, "tiling-smem", "q1")
		if hint == "" || len(lh.lastRecalledPairIDs) != 1 {
			t.Fatalf("iter %d: expected recalled pair, got hint=%q ids=%v", i, hint, lh.lastRecalledPairIDs)
		}
		lh.Observe(ctx, Candidate{
			ID: "c-fail", ParentID: "root", Family: "tiling-smem", Valid: false,
		}, "a", "b", "compile", nil, sum)
	}
	if hintAfter := lh.RecallForMode(ctx, "tiling-smem", "q2"); strings.Contains(hintAfter, "SLOW->FAST") {
		t.Fatalf("expected pair deactivated after 3 failures, still recalled: %q", hintAfter)
	}

	// 3. 5D cluster-center profiling gate returns false for non-centroid duplicates when pool > k.
	for i := 0; i < 8; i++ {
		arch.All = append(arch.All, &Candidate{
			ID:            "cand-" + string(rune('a'+i)),
			Valid:         true,
			SpeedupPct:    float64(i % 3 * 10),
			RegsPerThread: ((i % 3) + 1) * 32,
			SMemBytes:     ((i % 3) + 1) * 4096,
		})
	}
	profCount := 0
	for i := 0; i < 8; i++ {
		if shouldProfileCandidateByCluster(arch, "cand-"+string(rune('a'+i)), float64(i%3*10), nil, 3) {
			profCount++
		}
	}
	if profCount > 4 {
		t.Fatalf("expected cluster gating to prune profiling calls, got %d/8", profCount)
	}

	// 4. Lowered IR diagnostic integration via real karsi-verify binary when available.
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
