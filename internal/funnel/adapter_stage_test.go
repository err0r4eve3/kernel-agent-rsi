package funnel

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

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
