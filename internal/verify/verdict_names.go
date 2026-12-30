package verify

import "strings"

// verdictSynonyms maps every name that a quick test or an oracle gives to a failed kernel to the name that a
// full score gives to the same failure. Code that compares a verdict with one of these names must call
// CanonicalVerdict first; check D5 in scripts/defect_class_check.go enforces it.
var verdictSynonyms = map[string]string{
	"FAIL_COMPILE":      "COMPILE_ERROR",
	"FAIL_CHECK":        "INCORRECT",
	"FAIL_CORNER_CHECK": "INCORRECT",
	"INCORRECT_ORACLE":  "INCORRECT",
}

// CanonicalVerdict returns the full-score name of a failure, in upper case. Quick tests stop before they have
// a verdict when a static check or a lock rejects the draft, so an empty verdict is named by its error stage.
// Every other verdict keeps its name: a quick win is not yet a GAIN.
func CanonicalVerdict(verdict, errorStage string) string {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	if v == "" {
		switch strings.ToLower(strings.TrimSpace(errorStage)) {
		case "t0", "lint", "lock":
			return "REJECTED_T0"
		case "compile":
			return "COMPILE_ERROR"
		case "check", "corner_check", "oracle":
			return "INCORRECT"
		}
		return ""
	}
	if name, ok := verdictSynonyms[v]; ok {
		return name
	}
	return v
}

// IsBrokenSource reports whether the verdict says that the source itself is unusable: it was refused, does not
// build, or computes wrong results. A faulty measurement or evaluation is no such verdict.
func IsBrokenSource(verdict, errStage string) bool {
	switch CanonicalVerdict(verdict, errStage) {
	case "REJECTED_T0", "REJECTED_BY_EDIT_RULES", "COMPILE_ERROR", "SANITIZER_ERROR", "INCORRECT":
		return true
	}
	return false
}

// IsSlowerVerdict reports that a correct kernel was measured and did not beat its parent or the baseline.
func IsSlowerVerdict(verdict string) bool {
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
	case "PASS_SLOWER", "PASS_SLOWER_THAN_PARENT", "PASS_SLOWER_ON_TAIL", "REGRESSION", "REGRESSION_VS_PARENT", "NO_GAIN":
		return true
	}
	return false
}
