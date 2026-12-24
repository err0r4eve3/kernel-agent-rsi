package campaign

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func openTestStore(t *testing.T) *store.DB {
	t.Helper()
	db, err := store.Open(filepath.Join(t.TempDir(), "camp.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestWeightedGeomeanDecisionsAndGuardrails(t *testing.T) {
	maxReg := 2.0
	proto := store.Protocol{
		Name:                 "p1",
		WorkloadKind:         "micro",
		PrimaryMetric:        "latency_us",
		Direction:            "minimize",
		MinReplicates:        3,
		MinWinPct:            2.0,
		MaxCellRegressionPct: &maxReg,
		NoiseFloorPct:        0.5,
	}
	cells := []store.ProtocolCell{
		{CellIndex: 0, Label: "small", Weight: 1.0},
		{CellIndex: 1, Label: "large", Weight: 3.0},
	}

	// Under-replicated cell must yield INVALID.
	inv := EvaluateDecision(proto, cells,
		map[int]CellMetric{0: {Value: 90, Replicates: 2}, 1: {Value: 80, Replicates: 3}},
		map[int]CellMetric{0: {Value: 100, Replicates: 3}, 1: {Value: 100, Replicates: 3}},
	)
	if inv.Verdict != VerdictInvalid {
		t.Fatalf("expected INVALID, got %s (%s)", inv.Verdict, inv.Reason)
	}

	// Large cell wins strongly, but small cell regresses -5% (> 2% guardrail) -> LOSS.
	guard := EvaluateDecision(proto, cells,
		map[int]CellMetric{0: {Value: 105.26, Replicates: 3}, 1: {Value: 70, Replicates: 3}},
		map[int]CellMetric{0: {Value: 100, Replicates: 3}, 1: {Value: 100, Replicates: 3}},
	)
	if guard.Verdict != VerdictLoss {
		t.Fatalf("expected LOSS from per-cell regression guardrail, got %s (%s)", guard.Verdict, guard.Reason)
	}

	// Clean WIN across both cells.
	win := EvaluateDecision(proto, cells,
		map[int]CellMetric{0: {Value: 95, Replicates: 3}, 1: {Value: 90, Replicates: 3}},
		map[int]CellMetric{0: {Value: 100, Replicates: 3}, 1: {Value: 100, Replicates: 3}},
	)
	if win.Verdict != VerdictWin || win.WeightedGeomeanDeltaPct == nil || *win.WeightedGeomeanDeltaPct < 8.0 {
		t.Fatalf("expected WIN >8%%, got %+v", win)
	}

	// Within noise floor -> NEUTRAL.
	neut := EvaluateDecision(proto, cells,
		map[int]CellMetric{0: {Value: 99.8, Replicates: 3}, 1: {Value: 99.9, Replicates: 3}},
		map[int]CellMetric{0: {Value: 100, Replicates: 3}, 1: {Value: 100, Replicates: 3}},
	)
	if neut.Verdict != VerdictNeutral {
		t.Fatalf("expected NEUTRAL, got %s", neut.Verdict)
	}
}

func TestCampaignSealingAndAutoStopping(t *testing.T) {
	ctx := context.Background()
	db := openTestStore(t)
	mgr := NewManager(db)

	root := t.TempDir()
	script := filepath.Join(root, "bench.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho ok\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	maxBarren := 2
	maxRounds := 5
	target := 15.0
	_, sealed, err := mgr.OpenCampaign(ctx, "camp-1", "MLA", store.Protocol{
		Name:                 "p-stop",
		WorkloadKind:         "micro",
		PrimaryMetric:        "latency_us",
		Direction:            "minimize",
		MinReplicates:        3,
		MinWinPct:            1.0,
		NoiseFloorPct:        0.5,
		MaxBarrenRounds:      &maxBarren,
		MaxRounds:            &maxRounds,
		TargetImprovementPct: &target,
	}, []store.ProtocolCell{{CellIndex: 0, Label: "c0", Weight: 1.0}}, root, []string{"bench.sh"})
	if err != nil || len(sealed) != 1 {
		t.Fatalf("OpenCampaign: sealed=%d err=%v", len(sealed), err)
	}

	// Round 1 barren -> stays active.
	if _, err := mgr.OpenRound(ctx, "camp-1", "root"); err != nil {
		t.Fatal(err)
	}
	res1, err := mgr.CloseRound(ctx, "camp-1", false, "", 0, "no gain")
	if err != nil || res1.Closed || res1.BarrenCount != 1 {
		t.Fatalf("round 1 unexpected: %+v err=%v", res1, err)
	}

	// Round 2 barren -> Plateau auto-close.
	if _, err := mgr.OpenRound(ctx, "camp-1", "root"); err != nil {
		t.Fatal(err)
	}
	res2, err := mgr.CloseRound(ctx, "camp-1", false, "", 0, "still no gain")
	if err != nil || !res2.Closed || res2.CloseReason == nil || *res2.CloseReason != ClosePlateau {
		t.Fatalf("expected Plateau auto-close, got %+v err=%v", res2, err)
	}

	// Tampering with sealed script must fail verification.
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho tampered\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := mgr.VerifySealed(ctx, "camp-1", root); err == nil {
		t.Fatal("expected VerifySealed to detect tampered bench.sh")
	}
}

func TestDynamicRooflineHeadroom(t *testing.T) {
	rep, err := ComputeHeadroom([]RegimeInput{
		{
			Name:   "decode-bs8",
			StepMs: 10.0,
			Weight: 2.0,
			RooflineRows: []RooflineRow{
				{LayerKind: "attn", Operator: "mla_fused", Role: "fused", LayerTotalMs: 0},
				{LayerKind: "attn", Operator: "qk", Role: "sub", Parent: "mla_fused", LayerTotalMs: 2.0, Passes: 2},
				{LayerKind: "attn", Operator: "pv", Role: "sub", Parent: "mla_fused", LayerTotalMs: 2.0, Passes: 2},
				{LayerKind: "ffn", Operator: "rms", Role: "op", LayerTotalMs: 0.5},
				{LayerKind: "ffn", Operator: "gemm", Role: "op", LayerTotalMs: 3.0},
			},
			ProfileBlocks: []ProfileBlock{
				{Ops: []OpKey{{LayerKind: "attn", Operator: "mla_fused"}}, MeasuredMs: 4.0}, // floor=2.0 -> 2.0ms headroom
				{Ops: []OpKey{{LayerKind: "ffn", Operator: "rms"}}, MeasuredMs: 0.8},        // floor=0.5 -> 0.3ms headroom
			},
			RelayoutBlocks: []RelayoutBlock{{Edge: "qk->pv", MeasuredMs: 0.2}},
		},
	}, []OpKey{
		{LayerKind: "attn", Operator: "mla_fused"},
		{LayerKind: "attn", Operator: "qk"},
		{LayerKind: "ffn", Operator: "rms"},
		{LayerKind: "ffn", Operator: "gemm"},
	})
	if err != nil {
		t.Fatalf("ComputeHeadroom: %v", err)
	}
	if math.Abs(rep.E2ECeilingPct-25.0) > 1e-6 {
		t.Fatalf("expected 25.0%% E2E ceiling ((2.0+0.3+0.2)/10), got %.4f%%", rep.E2ECeilingPct)
	}
	byOp := make(map[string]OpHeadroom)
	for _, ob := range rep.Regimes[0].OpBreakdowns {
		byOp[ob.Op.Operator] = ob
	}
	if byOp["mla_fused"].Status != "exact" || byOp["qk"].Status != "subsumed" || byOp["gemm"].Status != "unprofiled" || byOp["gemm"].HeadroomMs != nil {
		t.Fatalf("unexpected statuses: %+v", byOp)
	}
	if len(rep.RankedTargets) == 0 || rep.RankedTargets[0].Op.Operator != "mla_fused" {
		t.Fatalf("expected mla_fused ranked #1, got %+v", rep.RankedTargets)
	}
}

func writeArtifact(t *testing.T, dir, name string, cells map[string][]float64) string {
	t.Helper()
	p := filepath.Join(dir, name)
	b, _ := json.Marshal(ArtifactMeasurement{Cells: cells})
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestCriticalReviewClaimAndStop(t *testing.T) {
	ctx := context.Background()
	db := openTestStore(t)
	mgr := NewManager(db)
	root := t.TempDir()
	script := filepath.Join(root, "harness.sh")
	_ = os.WriteFile(script, []byte("ok"), 0o644)

	proto := store.Protocol{Name: "rev-p", WorkloadKind: "micro", PrimaryMetric: "latency_us", Direction: "minimize", MinReplicates: 3, MinWinPct: 2.0, NoiseFloorPct: 0.5}
	cells := []store.ProtocolCell{{CellIndex: 0, Label: "c0", Weight: 1.0}}
	if _, _, err := mgr.OpenCampaign(ctx, "c-rev", "Review", proto, cells, root, []string{"harness.sh"}); err != nil {
		t.Fatal(err)
	}

	refArt := writeArtifact(t, root, "ref.json", map[string][]float64{"0": {100, 100, 100}})
	subArt := writeArtifact(t, root, "sub.json", map[string][]float64{"0": {90, 90, 90}}) // true ~11.11% ratio speedup

	// Exaggerated claim must be rejected as NOT_SUPPORTED.
	exag, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-rev", TargetID: "cand-1", Claim: "Claimed 30% speedup",
		ClaimedDeltaPct: 30.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		SealRoot: root, Protocol: proto, Cells: cells,
	})
	if err != nil || exag.Passed || exag.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("expected NOT_SUPPORTED for exaggerated claim, got %+v err=%v", exag, err)
	}

	// Honest claim must pass CONFIRMED (minimize latency reduction: (100 - 90) / 100 = 10.00%).
	honest, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-rev", TargetID: "cand-1", Claim: "Measured 10.0% latency reduction",
		ClaimedDeltaPct: 10.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		SealRoot: root, Protocol: proto, Cells: cells,
	})
	if err != nil || !honest.Passed || honest.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED for honest claim, got %+v err=%v", honest, err)
	}

	// Premature stop with high headroom and unexamined families -> CONTINUE_RECOMMENDED with 3 continuations.
	stopRes, err := ReviewStop(ctx, db, StopReviewRequest{
		CampaignID:         "c-rev",
		TargetID:           "round-3",
		TerminationClass:   "Plateau",
		BudgetRemaining:    5,
		UnexaminedFamilies: []string{"split-kv", "swizzle", "vec4", "prefetch"},
		Headroom:           &HeadroomReport{E2ECeilingPct: 18.0},
	})
	if err != nil || stopRes.Passed || stopRes.Verdict != "CONTINUE_RECOMMENDED" || len(stopRes.Continuations) != 3 {
		t.Fatalf("expected CONTINUE_RECOMMENDED with 3 continuations, got %+v err=%v", stopRes, err)
	}

	// Stop when ceiling exhausted -> EXIT_JUSTIFIED.
	exitRes, err := ReviewStop(ctx, db, StopReviewRequest{
		CampaignID:         "c-rev",
		TargetID:           "round-4",
		TerminationClass:   "HardwareCeiling",
		BudgetRemaining:    2,
		UnexaminedFamilies: []string{"prefetch"},
		Headroom:           &HeadroomReport{E2ECeilingPct: 0.4},
	})
	if err != nil || !exitRes.Passed || exitRes.Verdict != "EXIT_JUSTIFIED" {
		t.Fatalf("expected EXIT_JUSTIFIED, got %+v err=%v", exitRes, err)
	}

	// Tampered sealed script must force NOT_SUPPORTED even on honest numbers.
	_ = os.WriteFile(script, []byte("hacked"), 0o644)
	tamp, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-rev", TargetID: "cand-2", Claim: "Measured 11.1% speedup",
		ClaimedDeltaPct: 11.11, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		SealRoot: root, Protocol: proto, Cells: cells,
	})
	if err != nil || tamp.Passed || tamp.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("expected NOT_SUPPORTED after tampering sealed script, got %+v err=%v", tamp, err)
	}
}
