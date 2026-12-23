package funnel

import (
	"math"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func fptr(v float64) *float64 { return &v }

func TestAggregateVerdictsGeomeanVsTotalTime(t *testing.T) {
	// Small shape: 2x slower (10 -> 20us). Large shape: 2x faster (1000 -> 500us).
	// Total time drops dramatically (~48.5%), whereas geomean ratio is 1.0 (0%).
	verdicts := []verify.VerdictResult{
		{Case: 1, Verdict: "GAIN", ControlUs: fptr(10), CandidateUs: fptr(20)},
		{Case: 2, Verdict: "GAIN", ControlUs: fptr(1000), CandidateUs: fptr(500)},
	}
	tot := AggregateVerdictsWithMode(verdicts, nil, "total_time")
	geo := AggregateVerdictsWithMode(verdicts, nil, "geomean")
	if tot.GainPct < 45.0 {
		t.Fatalf("expected total_time gain > 45%%, got %.2f%%", tot.GainPct)
	}
	if math.Abs(geo.GainPct) > 0.01 {
		t.Fatalf("expected geomean gain ~0%%, got %.4f%%", geo.GainPct)
	}
}
