package datarsi

import (
	"cmp"
	"encoding/json"
	"regexp"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const failureReasonBytes = 400

var (
	// caseListRe matches what the harness puts before the text of the cases that failed the same way.
	caseListRe = regexp.MustCompile(`^cases \[[\d ]*\]: `)
	// exceptionLineRe matches a line that names a Python exception, as a traceback or as repr() writes it.
	exceptionLineRe = regexp.MustCompile(`^(?:[A-Za-z_]\w*\.)*(?:[A-Z]\w*(?:Error|Exception)|OutOfResources)(?:: ?|\(|$)`)
	// compilerPlaceRe matches the first line of a Triton error, which gives the place in the source and no reason.
	compilerPlaceRe = regexp.MustCompile(`^[\w.]*CompilationError: at \d+:\d+:$`)
	// noOutputRe matches the failure of a contract probe that got no output to compare.
	noOutputRe = regexp.MustCompile(`\bcandidate (?:raised|failed to load|did not build)\b`)
	// sideNoteRe matches the lines around an error that say nothing about it.
	sideNoteRe = regexp.MustCompile(`^(?:File "|Warning: |compiled \d+ kernel binar|\.\.\.\[truncated\]|T1 compile failed on case)`)
)

// HasNoOutput tells that the kernel of the step raised an error in a contract probe. Earlier releases gave such a step
// the verdict of a wrong result, also when the compiler had refused the kernel.
func (s CorpusStep) HasNoOutput() bool { return noOutputRe.MatchString(s.Failure) }

// FailureReason returns the line in the result of a submission that says why its kernel failed: the rule that refused
// it, else the exception, else the first failed check. It is "" for a kernel that is correct, and for a result that
// holds no error text.
func FailureReason(resultJSON string) string {
	var res struct {
		Verdict    string `json:"verdict"`
		Stage      string `json:"stage"`
		ErrorStage string `json:"error_stage"`
		LintResult struct {
			Errors []verify.LintDiagnostic `json:"errors"`
		} `json:"lint_result"`
		MicroDiagnostic string `json:"micro_diagnostic"` // of a quick check
		MicroFailure    struct {
			Diagnostic string `json:"diagnostic"`
		} `json:"micro_failure"` // of a score
		Errors      []string `json:"errors"`
		CornerError string   `json:"corner_error"`
		Diagnostic  string   `json:"diagnostic"`
		Reason      string   `json:"reason"`
	}
	if json.Unmarshal([]byte(resultJSON), &res) != nil {
		return ""
	}
	switch verify.OutcomeOf(res.Verdict, cmp.Or(res.ErrorStage, res.Stage)) {
	case verify.OutcomeFaster, verify.OutcomeSlower, verify.OutcomeMixed, verify.OutcomeUndecided:
		return ""
	}
	if errs := res.LintResult.Errors; len(errs) > 0 {
		return clipUnredacted(errs[0].RuleID+": "+errs[0].Message, failureReasonBytes)
	}
	// The error text of a contract probe starts with the probes and the precondition, which can fill the whole line.
	texts := append([]string{res.MicroDiagnostic, res.MicroFailure.Diagnostic}, res.Errors...)
	for _, text := range append(texts, res.CornerError, res.Diagnostic, res.Reason) {
		if line := reasonLine(text); line != "" {
			return clipUnredacted(line, failureReasonBytes)
		}
	}
	return ""
}

// reasonLine picks the last exception of an error text, else its first line. The start of a traceback names the frames
// of the harness, and the start of a Triton error is a place and an excerpt of the source. Triton writes the reason
// below the "^" that marks the place, often without the name of an exception.
func reasonLine(text string) string {
	var first, place, exception string
	afterMark, trace := false, false
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(caseListRe.ReplaceAllString(strings.TrimSpace(line), ""))
		marked := afterMark
		afterMark = false
		switch {
		case line == "":
		case strings.Trim(line, "^~ ") == "":
			afterMark = true
		case strings.HasPrefix(line, "Traceback ("):
			trace = true
		case compilerPlaceRe.MatchString(line):
			place, trace = line, true
		case sideNoteRe.MatchString(line):
		case marked || exceptionLineRe.MatchString(line):
			exception = line
		case first == "" && !trace:
			first = line
		}
	}
	return cmp.Or(exception, place, first)
}
