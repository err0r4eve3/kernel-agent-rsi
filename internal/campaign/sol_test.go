package campaign

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

func TestComputeSOLScoreAndWeightedGaps(t *testing.T) {
	if got := ComputeSOLScore(2.0, 4.0, 2.0, true); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("at SOL floor want 1.0, got %v", got)
	}
	if got := ComputeSOLScore(4.0, 4.0, 2.0, true); math.Abs(got-0.5) > 1e-9 {
		t.Fatalf("at baseline want 0.5, got %v", got)
	}
	if got := ComputeSOLScore(3.0, 4.0, 2.0, false); got != 0.0 {
		t.Fatalf("invalid kernel want 0.0, got %v", got)
	}
	sum := ComputeWeightedSOL([]SOLCase{
		{Name: "fast", Weight: 1, CandMs: 2.0, BaseMs: 4.0, SOLFloorMs: 2.0, Valid: true},
		{Name: "slow", Weight: 3, CandMs: 4.0, BaseMs: 4.0, SOLFloorMs: 1.0, Valid: true},
	})
	if len(sum.ResidualGaps) != 2 || sum.ResidualGaps[0].Name != "slow" {
		t.Fatalf("expected 'slow' as top residual gap, got %+v", sum.ResidualGaps)
	}
}

func TestOptimizationDropoutStripsParasiticEdit(t *testing.T) {
	base := "int a = 1;\nint b = 2;\nint c = 3;"
	edits := []patch.EditOp{
		{Search: "int a = 1;", Replace: "int a = 10;"}, // real win (+0.30)
		{Search: "int b = 2;", Replace: "int b = 20;"}, // parasitic (0.00 gain)
	}
	res, err := RunOptimizationDropout(context.Background(), base, edits, 0.80, 0.005,
		func(_ context.Context, src string) (float64, bool, error) {
			if strings.Contains(src, "int a = 10;") {
				return 0.80, true, nil
			}
			return 0.50, true, nil
		})
	if err != nil {
		t.Fatalf("RunOptimizationDropout failed: %v", err)
	}
	if len(res.KeptEdits) != 1 || res.KeptEdits[0].Replace != "int a = 10;" {
		t.Fatalf("expected only real edit kept, got %+v", res.KeptEdits)
	}
	if len(res.DroppedIndices) != 1 || res.DroppedIndices[0] != 1 {
		t.Fatalf("expected parasitic edit[1] dropped, got %+v", res.DroppedIndices)
	}
}

func TestAllocateChildBudgetsConservesTotal(t *testing.T) {
	rep := HeadroomReport{
		RankedTargets: []RankedTarget{
			{Op: OpKey{LayerKind: "mla", Operator: "decode"}, WeightedCeilingPct: 30},
			{Op: OpKey{LayerKind: "mla", Operator: "rope"}, WeightedCeilingPct: 10},
			{Op: OpKey{LayerKind: "mla", Operator: "norm"}, WeightedCeilingPct: 5},
		},
	}
	slices := AllocateChildBudgets(rep, 10, 1)
	if len(slices) != 3 {
		t.Fatalf("expected 3 slices, got %d", len(slices))
	}
	sum := 0
	for _, s := range slices {
		if s.Budget < 1 {
			t.Fatalf("expected minPerChild=1, got %+v", s)
		}
		sum += s.Budget
	}
	if sum != 10 {
		t.Fatalf("expected exact budget sum 10, got %d (%+v)", sum, slices)
	}
	if slices[0].Budget <= slices[1].Budget {
		t.Fatalf("expected decode to receive largest share, got %+v", slices)
	}
}
