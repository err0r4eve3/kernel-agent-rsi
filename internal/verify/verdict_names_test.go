package verify

import "testing"

func TestVerdictNamesAgreeBetweenQuickAndScore(t *testing.T) {
	for _, tc := range []struct{ verdict, stage, canonical string }{
		{"FAIL_COMPILE", "compile", "COMPILE_ERROR"},
		{"fail_check ", "", "INCORRECT"},
		{"FAIL_CORNER_CHECK", "corner_check", "INCORRECT"},
		{"INCORRECT_ORACLE", "oracle", "INCORRECT"},
		{"", "lint", "REJECTED_T0"},
		{"", "T0", "REJECTED_T0"},
		{"", "check", "INCORRECT"},
		{"", "", ""},
		{"PASS_FASTER", "", "PASS_FASTER"}, // a quick win is no GAIN for the agent
		{"PASS_SLOWER", "", "PASS_SLOWER"},
		{"PASS_SLOWER_ON_TAIL", "", "PASS_SLOWER_ON_TAIL"},
		{"NOISY", "", "NOISY"},
	} {
		if got := CanonicalVerdict(tc.verdict, tc.stage); got != tc.canonical {
			t.Errorf("CanonicalVerdict(%q, %q) = %q, want %q", tc.verdict, tc.stage, got, tc.canonical)
		}
	}
	for quick, score := range verdictSynonyms {
		if CanonicalVerdict(score, "") != score {
			t.Errorf("%s maps to %s, which is a synonym itself", quick, score)
		}
	}
}
