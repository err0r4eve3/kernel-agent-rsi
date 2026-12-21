package harness

import "testing"

func TestSelectParetoCandidates(t *testing.T) {
	cands := []CaseScoreCandidate{
		{ID: "dom", CaseScores: map[int]float64{0: 0.5, 1: 0.5}},
		{ID: "specA", CaseScores: map[int]float64{0: 0.9, 1: 0.4}},
		{ID: "specB", CaseScores: map[int]float64{0: 0.6, 1: 0.8}},
	}
	got := SelectParetoCandidates(cands)
	if len(got) != 2 || got[0].ID != "specA" || got[1].ID != "specB" {
		t.Fatalf("expected [specA specB], got %+v", got)
	}
}

func TestValidateAndPromoteRules(t *testing.T) {
	replay := []RuleReplayCase{
		{Name: "bad_sync", Source: "if (tid < 32) { __syncthreads(); }", ExpectHit: true},
		{Name: "good_sync", Source: "__syncthreads(); out[tid] = v;", ExpectHit: false},
	}

	// 1. Invalid regex must be rejected.
	badRe, err := ValidateAndPromoteRules(nil, []VerifierRule{{ID: "r1", Pattern: "[unclosed"}}, replay)
	if err != nil || badRe.Approved {
		t.Fatalf("expected invalid regex rejection, got %+v (err=%v)", badRe, err)
	}

	// 2. Over-broad rule causing false positive on legal kernel must be rejected.
	fpRes, err := ValidateAndPromoteRules(nil, []VerifierRule{{ID: "r2", Pattern: "__syncthreads"}}, replay)
	if err != nil || fpRes.Approved || len(fpRes.FalsePositives) != 1 {
		t.Fatalf("expected false-positive rejection, got %+v (err=%v)", fpRes, err)
	}

	// 3. Precise rule catching bad sample with 0 false positives must be approved.
	okRes, err := ValidateAndPromoteRules(nil, []VerifierRule{{
		ID:       "r3",
		Pattern:  `if\s*\([^)]*\btid\b[^)]*\)\s*\{[^}]*__syncthreads`,
		Severity: "error",
	}}, replay)
	if err != nil || !okRes.Approved || okRes.CandidateHits != 1 {
		t.Fatalf("expected precise rule approval, got %+v (err=%v)", okRes, err)
	}
}
