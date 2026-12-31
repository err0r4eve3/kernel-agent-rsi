package verify

import (
	"slices"
	"strings"
)

// Outcome is what a verdict says about a kernel. Every verdict name belongs to exactly one outcome, so a decision
// asks for the outcome and does not list names. Check D10 rejects a list of names outside this file.
type Outcome int

const (
	OutcomeUnknown   Outcome = iota
	OutcomeFaster            // correct, measured, and faster
	OutcomeSlower            // correct, measured, and not faster
	OutcomeMixed             // correct, measured, faster on some cases and slower on others
	OutcomeUndecided         // correct, but the timing decides nothing
	OutcomeUntimed           // correct, and there is no timing to compare with
	OutcomeControl           // the control itself
	OutcomeBuilt             // compiled on request, and neither checked nor timed
	OutcomeUnchanged         // the machine code is that of the control, so nothing was checked or timed
	OutcomeScreened          // an early stage stopped it before the full correctness check
	OutcomeUntrusted         // the timing is implausible or its protocol was broken
	OutcomeNotBuilt          // the source was refused or does not build
	OutcomeWrong             // the kernel ran and is wrong: bad results or invalid memory use
	OutcomeBrokeOff          // the evaluation of this candidate ended without a result
	OutcomeVoided            // the environment failed, which says nothing about the candidate
)

// verdictOutcomes is the vocabulary of verdicts for one candidate, by full-score name.
var verdictOutcomes = map[string]Outcome{
	"GAIN":        OutcomeFaster,
	"PASS_FASTER": OutcomeFaster,

	"PASS_SLOWER":             OutcomeSlower,
	"PASS_SLOWER_THAN_PARENT": OutcomeSlower,
	"PASS_SLOWER_ON_TAIL":     OutcomeSlower,
	"REGRESSION":              OutcomeSlower,
	"REGRESSION_VS_PARENT":    OutcomeSlower,
	"NO_GAIN":                 OutcomeSlower,

	"MIXED":           OutcomeMixed,
	"CONTROL_ONLY":    OutcomeControl,
	"COMPILE_ONLY_OK": OutcomeBuilt,

	"NOISY":        OutcomeUndecided,
	"INCONCLUSIVE": OutcomeUndecided,
	"PASS_UNTIMED": OutcomeUntimed,

	"UNCHANGED_BINARY": OutcomeUnchanged,
	"UNCHANGED_ISA":    OutcomeUnchanged,

	"RESOURCE_CLIFF":     OutcomeScreened,
	"PRUNED_STATIC":      OutcomeScreened,
	"T1_SCREENED":        OutcomeScreened,
	"REJECTED_PREFLIGHT": OutcomeScreened,
	"REJECTED_T1_MICRO":  OutcomeScreened,
	"REJECTED_T1":        OutcomeScreened,
	"REJECTED_T2":        OutcomeScreened,

	"CHECK_MEASUREMENT":   OutcomeUntrusted,
	"SUSPICIOUS_TOO_FAST": OutcomeUntrusted,

	"REJECTED_T0":   OutcomeNotBuilt,
	"COMPILE_ERROR": OutcomeNotBuilt,

	"SANITIZER_ERROR": OutcomeWrong,
	"INCORRECT":       OutcomeWrong,

	"EVALUATION_ERROR": OutcomeBrokeOff,
	"RUNTIME_ERROR":    OutcomeBrokeOff,
	"TIMEOUT":          OutcomeBrokeOff,

	"INFRA_ERROR": OutcomeVoided,
	"VOID":        OutcomeVoided,
}

// verdictSynonyms maps every other name of a failure to the name that a full score gives to the same failure. Code that compares a verdict with one of these names must call CanonicalVerdict first; check D5 in
// scripts/defect_vocab_check.go enforces it.
var verdictSynonyms = map[string]string{
	"FAIL_COMPILE":           "COMPILE_ERROR",
	"COMPILE_ONLY_FAILED":    "COMPILE_ERROR",
	"FAIL_CHECK":             "INCORRECT",
	"FAIL_CORNER_CHECK":      "INCORRECT",
	"INCORRECT_ORACLE":       "INCORRECT",
	"REJECTED_BY_EDIT_RULES": "REJECTED_T0",
}

// stageVerdicts names the outcome of a run that stopped at an error stage and has no verdict of its own.
var stageVerdicts = map[string]string{
	"t0":      "REJECTED_T0",
	"t0_lint": "REJECTED_T0",
	"lint":    "REJECTED_T0",
	"lock":    "REJECTED_T0",

	"compile":   "COMPILE_ERROR",
	"sanitizer": "SANITIZER_ERROR",

	"check":               "INCORRECT",
	"corner_check":        "INCORRECT",
	"oracle":              "INCORRECT",
	"post_bench_replay":   "INCORRECT",
	"stateful_integrity":  "INCORRECT",
	"storage_overlap":     "INCORRECT",
	"output_layout":       "INCORRECT",
	"dtype_mismatch":      "INCORRECT",
	"candidate_oom":       "INCORRECT",
	"candidate_preflight": "INCORRECT",
	"thread_guard":        "INCORRECT",
	"graph_capture":       "INCORRECT",

	"identical_binary": "UNCHANGED_BINARY",
	"isa_noop":         "UNCHANGED_ISA",
	"resource_cliff":   "RESOURCE_CLIFF",
}

// CanonicalVerdict returns the full-score name of a failure, in upper case. Some runs stop before they have a
// verdict, so an empty verdict is named by its error stage.
func CanonicalVerdict(verdict, errorStage string) string {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	if v == "" {
		return stageVerdicts[strings.ToLower(strings.TrimSpace(errorStage))]
	}
	if name, ok := verdictSynonyms[v]; ok {
		return name
	}
	return v
}

// OutcomeOf classifies a verdict. An empty verdict is classified by its error stage.
func OutcomeOf(verdict, errorStage string) Outcome {
	return verdictOutcomes[CanonicalVerdict(verdict, errorStage)]
}

// IsBrokenSource reports whether the verdict says that the source itself is unusable: it was refused, does not
// build, or computes wrong results. A faulty measurement or evaluation is no such verdict.
func IsBrokenSource(verdict, errStage string) bool {
	o := OutcomeOf(verdict, errStage)
	return o == OutcomeNotBuilt || o == OutcomeWrong
}

// IsDisqualified reports that no speed of this candidate counts: the source is broken or its timing is implausible.
func IsDisqualified(verdict, errStage string) bool {
	return IsBrokenSource(verdict, errStage) || OutcomeOf(verdict, errStage) == OutcomeUntrusted
}

// SkippedCorrectness reports that the run ended before the correctness check could pass the candidate.
func SkippedCorrectness(verdict, errStage string) bool {
	switch OutcomeOf(verdict, errStage) {
	case OutcomeBuilt, OutcomeUnchanged, OutcomeScreened, OutcomeBrokeOff, OutcomeVoided:
		return true
	}
	return false
}

// IsSlowerVerdict reports that a correct kernel was measured and did not beat its parent or the baseline.
func IsSlowerVerdict(verdict string) bool {
	return OutcomeOf(verdict, "") == OutcomeSlower
}

// StoppedEarly reports that a run which ended at this stage never passed the full correctness check. The stage is
// an error stage, or the last stage that a screen reached.
func StoppedEarly(stage string) bool {
	s := strings.ToLower(strings.TrimSpace(stage))
	switch s {
	case "preflight", "compile_only", "t1_micro", "t1":
		return true
	}
	return stageVerdicts[s] != ""
}

// caseSeverity orders the verdicts of single cases from best to worst. A wrong result is the worst, because a
// faulty measurement can be repeated.
var caseSeverity = []string{"GAIN", "CONTROL_ONLY", "INCONCLUSIVE", "NOISY", "REGRESSION", "CHECK_MEASUREMENT", "INCORRECT"}

// WorstVerdict returns the worst verdict of the cases, or "" when it knows none of them.
func WorstVerdict(verdicts []VerdictResult) string {
	worst := -1
	for _, v := range verdicts {
		worst = max(worst, slices.Index(caseSeverity, v.Verdict))
	}
	if worst < 0 {
		return ""
	}
	return caseSeverity[worst]
}
