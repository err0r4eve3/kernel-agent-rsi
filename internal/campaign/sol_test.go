package campaign

import (
	"math"
	"testing"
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
