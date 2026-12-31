package verify

import (
	"strings"
	"testing"
)

// The tables must close: a synonym or a stage that leads to a name without an outcome would be read as unknown.
func TestVerdictVocabularyIsClosed(t *testing.T) {
	for name, to := range verdictSynonyms {
		if verdictOutcomes[to] == OutcomeUnknown {
			t.Errorf("synonym %s leads to %s, which has no outcome", name, to)
		}
		if verdictOutcomes[name] != OutcomeUnknown {
			t.Errorf("%s is a synonym and has an outcome of its own", name)
		}
	}
	for stage, to := range stageVerdicts {
		if verdictOutcomes[to] == OutcomeUnknown {
			t.Errorf("stage %s leads to %s, which has no outcome", stage, to)
		}
		if stage != strings.ToLower(stage) || !StoppedEarly(strings.ToUpper(stage)) {
			t.Errorf("stage %s: a run that stopped there counts as checked", stage)
		}
	}
	for name, o := range verdictOutcomes {
		if o == OutcomeUnknown {
			t.Errorf("%s has no outcome", name)
		}
		if IsDisqualified(name, "") && (SkippedCorrectness(name, "") || IsSlowerVerdict(name)) {
			t.Errorf("%s is in two exclusive groups", name)
		}
	}
}

func TestWorstVerdictPrefersAWrongResult(t *testing.T) {
	rows := func(names ...string) (out []VerdictResult) {
		for _, n := range names {
			out = append(out, VerdictResult{Verdict: n})
		}
		return out
	}
	for _, tc := range []struct {
		rows []VerdictResult
		want string
	}{
		{rows("GAIN", "INCORRECT", "CHECK_MEASUREMENT"), "INCORRECT"}, // a repeat cannot repair a wrong result
		{rows("CHECK_MEASUREMENT", "REGRESSION"), "CHECK_MEASUREMENT"},
		{rows("GAIN", "NOISY", "CONTROL_ONLY"), "NOISY"},
		{rows("SOMETHING_NEW"), ""},
		{nil, ""},
	} {
		if got := WorstVerdict(tc.rows); got != tc.want {
			t.Errorf("WorstVerdict(%v) = %q, want %q", tc.rows, got, tc.want)
		}
	}
}
