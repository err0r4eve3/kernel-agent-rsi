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

	// 4. Anchor guard: reject replay suites with 0 legal anchor cases (Validation Trap, arXiv:2610.11464).
	badOnly := []RuleReplayCase{{Name: "bad_sync", Source: "if (tid < 32) { __syncthreads(); }", ExpectHit: true}}
	noAnchor, err := ValidateAndPromoteRules(nil, []VerifierRule{{ID: "r4", Pattern: `if\s*\([^)]*\btid\b`}}, badOnly)
	if err != nil || noAnchor.Approved {
		t.Fatalf("expected 0-legal-anchor rejection, got %+v (err=%v)", noAnchor, err)
	}

	// 5. Vacuous regex guard: reject match-all or bare <3-char alphanumeric patterns.
	for _, pat := range []string{".*", ".+", "^.*$", "if", "x"} {
		vacRes, err := ValidateAndPromoteRules(nil, []VerifierRule{{ID: "rv", Pattern: pat}}, replay)
		if err != nil || vacRes.Approved {
			t.Fatalf("expected vacuous regex %q rejected, got %+v (err=%v)", pat, vacRes, err)
		}
	}

	// 6. Greedy marginal-recall pruning: drop redundant zero-hit piggybacking rule.
	prunedRes, err := ValidateAndPromoteRules(nil, []VerifierRule{
		{ID: "r-good", Pattern: `if\s*\([^)]*\btid\b[^)]*\)\s*\{[^}]*__syncthreads`, Severity: "error"},
		{ID: "r-dead", Pattern: `never_matches_anything_12345`, Severity: "error"},
	}, replay)
	if err != nil || !prunedRes.Approved || len(prunedRes.MergedRules) != 1 || prunedRes.MergedRules[0].ID != "r-good" {
		t.Fatalf("expected redundant rule pruned and good rule approved, got %+v (err=%v)", prunedRes, err)
	}
	if len(prunedRes.PrunedRuleIDs) != 1 || prunedRes.PrunedRuleIDs[0] != "r-dead" {
		t.Fatalf("expected PrunedRuleIDs=[r-dead], got %+v", prunedRes.PrunedRuleIDs)
	}
}
