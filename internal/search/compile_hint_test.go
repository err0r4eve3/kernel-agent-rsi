package search

import (
	"strings"
	"testing"
)

func TestCompileHintNamesTheCause(t *testing.T) {
	r := &optimizeRun{}
	for errs, want := range map[string]string{
		"cases [1 5]: compile step timed out after 1m0s: context deadline exceeded": "did not finish in time",
		"keyerror: 'keyword argument maxnreg was specified but unrecognised'":       "remove maxnreg",
		"outofresources: out of resource: shared memory, required: 98304":           "65536 B",
		"syntaxerror: invalid syntax":                                               "Fix the compiler error",
	} {
		if got := r.compileHint(errs); !strings.Contains(got, want) {
			t.Errorf("%q: hint %q lacks %q", errs, got, want)
		}
	}
}
