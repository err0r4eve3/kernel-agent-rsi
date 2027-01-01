package funnel

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// The reason named the total time also when the campaign ranks by the geometric mean.
func TestTheReasonNamesTheObjectiveThatDidNotImprove(t *testing.T) {
	t.Parallel()
	for mode, want := range map[string]string{"": "total_time", "geomean": "geomean"} {
		s := &screenRun{}
		agg := AggregateVerdictsWithMode(nil, nil, mode)
		agg.HasGain, agg.GainPct = true, -1
		s.applyAggregate(agg)
		if !strings.Contains(s.rep.Reason, "the "+want+" objective") {
			t.Errorf("mode %q: %s", mode, s.rep.Reason)
		}
	}
}

// Two pairs are too few for any verdict, so a run with two spent its GPU time on an INCONCLUSIVE result.
func TestATimingRunHasEnoughPairsForAVerdict(t *testing.T) {
	t.Parallel()
	for procs, want := range map[int]int{0: 4, 2: minVerdictPairs, 3: 3, 8: 8} {
		cfg := ScreenConfig{PairedProcs: procs, OutputDir: t.TempDir()}
		if err := cfg.withDefaults(); err != nil || cfg.PairedProcs != want {
			t.Errorf("%d pairs asked, %d run, want %d (%v)", procs, cfg.PairedProcs, want, err)
		}
	}
}

// T2 must name the failed check for every stage that T1 keeps.
func TestT2KeepsTheStageThatTheAdapterNamed(t *testing.T) {
	t.Parallel()
	for _, stage := range adapterFailureStages {
		s := &screenRun{}
		s.rep.Verdicts = []verify.VerdictResult{{Case: 1, Verdict: "INCORRECT", Reasons: []string{stage + ": broken"}}}
		s.applyAggregate(Aggregate{HasBad: true})
		if s.rep.ErrorStage != stage || s.rep.DiagnosticTrace == "" {
			t.Errorf("stage %s reported as %q with trace %q", stage, s.rep.ErrorStage, s.rep.DiagnosticTrace)
		}
	}
}
