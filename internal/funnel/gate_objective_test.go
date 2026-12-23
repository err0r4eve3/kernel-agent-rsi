package funnel

import "testing"

// The T1 gate must judge the objective that the search optimizes: a gate on total time throws away
// geomean winners, and it lets geomean losers through to T2.
func TestT1RegressionGateUsesTheObjective(t *testing.T) {
	small := []T1CaseResult{{Case: 1, ControlUs: 10000, CandidateUs: 10500}, {Case: 2, ControlUs: 10, CandidateUs: 5}}
	large := []T1CaseResult{{Case: 1, ControlUs: 10000, CandidateUs: 9900}, {Case: 2, ControlUs: 10, CandidateUs: 15}}
	for _, tc := range []struct {
		name, mode string
		summary    []T1CaseResult
		pruned     bool
	}{
		{"geomean winner", "geomean", small, false},
		{"geomean loser", "geomean", large, true},
		{"total-time loser", "total_time", small, true},
		{"total-time winner", "total_time", large, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &screenRun{cfg: ScreenConfig{ObjectiveMode: tc.mode, T1PruneMaxRegressionPct: -2}, rep: ScreenReport{T1Summary: tc.summary}}
			if done, err := s.gateT1(); err != nil || done != tc.pruned {
				t.Fatalf("pruned=%t err=%v, want pruned=%t (%s)", done, err, tc.pruned, s.t1RejectReason)
			}
		})
	}
}
