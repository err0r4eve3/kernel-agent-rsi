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
	t.Parallel()
	maxReg := 2.0
	proto := store.Protocol{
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

func TestCampaignSealingVerification(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestStore(t)

	root := t.TempDir()
	script := filepath.Join(root, "bench.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho ok\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-1", Name: "MLA", State: "active"}); err != nil {
		t.Fatal(err)
	}
	sealed, err := db.RecordSealedManifest(ctx, "camp-1", root, []string{"bench.sh"})
	if err != nil || len(sealed) != 1 {
		t.Fatalf("RecordSealedManifest: sealed=%d err=%v", len(sealed), err)
	}
	if _, err := db.VerifySealedManifests(ctx, "camp-1", root); err != nil {
		t.Fatalf("VerifySealedManifests clean: %v", err)
	}
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho tampered\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := db.VerifySealedManifests(ctx, "camp-1", root); err == nil {
		t.Fatal("expected VerifySealedManifests to detect tampered bench.sh")
	}
}

func TestDynamicRooflineHeadroom(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	ctx := context.Background()
	db := openTestStore(t)
	root := t.TempDir()
	script := filepath.Join(root, "harness.sh")
	_ = os.WriteFile(script, []byte("ok"), 0o644)

	proto := store.Protocol{Direction: "minimize", MinReplicates: 3, MinWinPct: 2.0, NoiseFloorPct: 0.5}
	cells := []store.ProtocolCell{{CellIndex: 0, Label: "c0", Weight: 1.0}}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-rev", Name: "Review", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.RecordSealedManifest(ctx, "c-rev", root, []string{"harness.sh"}); err != nil {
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

	// Tampered sealed script must force NOT_SUPPORTED even on honest numbers (10.0%).
	_ = os.WriteFile(script, []byte("hacked"), 0o644)
	tamp, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-rev", TargetID: "cand-2", Claim: "Measured 10.0% latency reduction",
		ClaimedDeltaPct: 10.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		SealRoot: root, Protocol: proto, Cells: cells,
	})
	if err != nil || tamp.Passed || tamp.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("expected NOT_SUPPORTED after tampering sealed script, got %+v err=%v", tamp, err)
	}
	hasSealFinding := false
	for _, f := range tamp.Findings {
		if f.TracedTo == "sealed_manifests" && f.Severity == "CRITICAL" {
			hasSealFinding = true
			break
		}
	}
	if !hasSealFinding {
		t.Fatalf("expected CRITICAL finding traced to sealed_manifests, got %+v", tamp.Findings)
	}
}

func TestReviewClaimUseMedianAndTotalTime(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestStore(t)
	root := t.TempDir()
	proto := store.Protocol{Direction: "minimize", MinReplicates: 3, MinWinPct: 1.0, NoiseFloorPct: 0.2}
	cells := []store.ProtocolCell{
		{CellIndex: 0, Label: "c0", Weight: 1.0},
		{CellIndex: 1, Label: "c1", Weight: 1.0},
	}
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-med", Name: "Median", State: "active"}); err != nil {
		t.Fatal(err)
	}
	// Outliers (1000) skew mean massively; median stays 100 vs 100 (0% on c0) and 300 vs 180 (40% on c1).
	// Hand-calculated:
	//   - median + total_time: 1 - (100+180)/(100+300) = 1 - 280/400 = 30.00%
	//   - median + geomean:    1 - sqrt((100/100)*(180/300)) = 1 - sqrt(0.6) ~= 22.54%
	//   - mean   + total_time: ref=(400+300)=700, sub=280 -> 60.00%
	refArt := writeArtifact(t, root, "ref_m.json", map[string][]float64{
		"0": {100, 100, 1000},
		"1": {300, 300, 300},
	})
	subArt := writeArtifact(t, root, "sub_m.json", map[string][]float64{
		"0": {100, 100, 100},
		"1": {180, 180, 180},
	})
	res, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-med", TargetID: "cand-m", Claim: "Median total_time 30% reduction",
		ClaimedDeltaPct: 30.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		Protocol: proto, Cells: cells, UseMedian: true, ObjectiveMode: "total_time",
	})
	if err != nil || !res.Passed || res.Verdict != "CONFIRMED" || res.RecomputedDeltaPct == nil || *res.RecomputedDeltaPct < 29.99 || *res.RecomputedDeltaPct > 30.01 {
		t.Fatalf("expected CONFIRMED (~30%%) under median+total_time, got %+v err=%v", res, err)
	}
	// Isolating ObjectiveMode: same median inputs under default geomean (~22.54%) must reject the 30% claim.
	resGeo, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-med", TargetID: "cand-m-geo", Claim: "Median geomean 30% reduction",
		ClaimedDeltaPct: 30.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		Protocol: proto, Cells: cells, UseMedian: true, ObjectiveMode: "",
	})
	if err != nil || resGeo.Passed || resGeo.Verdict != "NOT_SUPPORTED" || resGeo.RecomputedDeltaPct == nil || *resGeo.RecomputedDeltaPct < 22.4 || *resGeo.RecomputedDeltaPct > 22.7 {
		t.Fatalf("expected NOT_SUPPORTED (~22.54%%) under median+geomean, got %+v err=%v", resGeo, err)
	}
	// Isolating UseMedian: same total_time mode with UseMedian=false (~60% due to 1000 outlier) must reject the 30% claim.
	resMean, err := ReviewClaim(ctx, db, ClaimReviewRequest{
		CampaignID: "c-med", TargetID: "cand-m2", Claim: "Mean total_time 30% reduction",
		ClaimedDeltaPct: 30.0, SubjectArtifact: subArt, ReferenceArtifact: refArt,
		Protocol: proto, Cells: cells, UseMedian: false, ObjectiveMode: "total_time",
	})
	if err != nil || resMean.Passed || resMean.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("expected NOT_SUPPORTED under mean+total_time with outlier, got %+v err=%v", resMean, err)
	}
}
