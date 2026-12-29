package funnel

import (
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func vr(caseID int, verdict string, ctrl, cand float64) verify.VerdictResult {
	red := 100 * (1 - cand/ctrl)
	return verify.VerdictResult{Case: float64(caseID), Verdict: verdict, ControlUs: &ctrl, CandidateUs: &cand, MeanReductionPct: &red}
}

// Regression for review finding P1-selection: any single GAIN passed even when another case
// regressed, and the objective was the mean of per-case percentages.
func TestAggregateVerdictsTotalTimeAndRegression(t *testing.T) {
	// Small case 20% faster, large case 5% slower: the mean of percentages is +7.5%,
	// but total time gets worse. Must not pass.
	agg := AggregateVerdicts([]verify.VerdictResult{
		vr(1, "GAIN", 10, 8),
		vr(2, "REGRESSION", 1000, 1050),
	}, nil)
	if agg.Pass() || agg.GainPct >= 0 || !agg.HasRegression || agg.WorstVerdict != "REGRESSION" {
		t.Fatalf("regressing large case must fail: %+v", agg)
	}

	// GAIN + INCONCLUSIVE with total-time improvement passes.
	agg = AggregateVerdicts([]verify.VerdictResult{
		vr(1, "GAIN", 1000, 900),
		vr(2, "INCONCLUSIVE", 10, 10.1),
	}, nil)
	if !agg.Pass() || agg.GainPct < 9.8 || agg.GainPct > 10.0 {
		t.Fatalf("expected pass with ~9.9%% total gain: %+v", agg)
	}

	// Weights let a frequently-called small shape dominate.
	agg = AggregateVerdicts([]verify.VerdictResult{
		vr(1, "GAIN", 10, 5),
		vr(2, "INCONCLUSIVE", 1000, 1010),
	}, map[int]float64{1: 1000, 2: 1})
	if !agg.Pass() || agg.GainPct < 40 {
		t.Fatalf("weighted objective should favour case 1: %+v", agg)
	}

	// CHECK_MEASUREMENT anywhere blocks promotion and is the worst verdict.
	agg = AggregateVerdicts([]verify.VerdictResult{
		vr(1, "GAIN", 1000, 500),
		{Case: float64(2), Verdict: "CHECK_MEASUREMENT"},
	}, nil)
	if agg.Pass() || agg.WorstVerdict != "CHECK_MEASUREMENT" {
		t.Fatalf("CHECK_MEASUREMENT must block: %+v", agg)
	}

	// NOISY anywhere blocks promotion.
	agg = AggregateVerdicts([]verify.VerdictResult{
		vr(1, "GAIN", 1000, 500),
		vr(2, "NOISY", 100, 99),
	}, nil)
	if agg.Pass() || !agg.HasNoisy {
		t.Fatalf("NOISY must block promotion: %+v", agg)
	}
}

func TestRound2PhysicsCRCAndBalancedOrderOffset(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// 1. checkPhysics downgrades GAIN to CHECK_MEASUREMENT when candidate is impossibly fast.
	ctrlUs, candUs := 100.0, 0.5
	s := screenRun{
		cfg: ScreenConfig{
			Verifier: vc,
			CaseSpecs: map[int]CasePhysicsSpec{
				1: {Bytes: 16 * 1024 * 1024, BandwidthGbps: 1000, LaunchUs: 2.0, Tolerance: 0.05},
			},
		},
		rep: ScreenReport{
			Passed:   true,
			Verdicts: []verify.VerdictResult{{Case: float64(1), Verdict: "GAIN", ControlUs: &ctrlUs, CandidateUs: &candUs}},
		},
	}
	s.checkPhysics()
	if s.rep.Passed || s.rep.Verdicts[0].Verdict != "CHECK_MEASUREMENT" {
		t.Fatalf("expected SUSPICIOUS_TOO_FAST downgraded to CHECK_MEASUREMENT, got %+v", s.rep)
	}

	// 2. CalibrateCRC accepts 2-element monotone grid with fnLoss == 1.0 (from updateUQ).
	if _, err := vc.CalibrateCRC([][]float64{{0.0, 1.0}, {0.0, 0.0}}, 0.1, false, 42); err != nil {
		t.Fatalf("expected CalibrateCRC to succeed on 2-element monotone grid: %v", err)
	}

	// 3. BalancedOrderOffset continues alternating schedule without bias and honors offset.
	off := BalancedOrderOffset(4, 8)
	if len(off) != 8 {
		t.Fatalf("expected 8 entries, got %d", len(off))
	}
	zeros := 0
	for _, x := range off {
		if x == 0 {
			zeros++
		}
	}
	if zeros != 4 {
		t.Fatalf("expected 50/50 balance in BalancedOrderOffset, got %v", off)
	}
	if want := []int{0, 1, 1, 0, 1, 0, 0, 1}; !slices.Equal(off, want) {
		t.Fatalf("BalancedOrderOffset(4, 8) = %v, want %v", off, want)
	}
	if got, want := BalancedOrderOffset(4, 4), []int{1, 0, 0, 1, 0, 1, 1, 0}; !slices.Equal(got, want) {
		t.Fatalf("BalancedOrderOffset(4, 4) = %v, want %v", got, want)
	}
	if got, want := BalancedOrderOffset(2, 2), []int{1, 0, 1, 0}; !slices.Equal(got, want) {
		t.Fatalf("BalancedOrderOffset(2, 2) = %v, want %v", got, want)
	}
}
