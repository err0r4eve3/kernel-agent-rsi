package adapter

import (
	"errors"
	"fmt"
	"strings"
	"syscall"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ErrInfra marks a broken evaluation environment (missing checker, failing control, dead worker).
// It says nothing about the candidate, so callers must not record it as a candidate verdict.
var ErrInfra = errors.New("evaluation infrastructure failure")

// ErrSetup marks an ErrInfra failure that waiting cannot clear, such as a missing program or a bad spec.
var ErrSetup = errors.New("setup must be corrected")

// These error_stage values carry ErrInfra and ErrSetup across the bridge process boundary.
const (
	infraStage = "infra"
	setupStage = "infra_setup"
)

func infraf(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrInfra}, args...)...)
}

func setupf(format string, args ...any) error {
	return infraf("%w: "+format, append([]any{ErrSetup}, args...)...)
}

// startf reports a program that did not start. A lack of processes or memory passes; a missing or
// unusable file does not.
func startf(what string, err error) error {
	if errors.Is(err, syscall.EAGAIN) || errors.Is(err, syscall.ENOMEM) || errors.Is(err, syscall.EMFILE) || errors.Is(err, syscall.ENFILE) {
		return infraf("cannot start %s: %w", what, err)
	}
	return setupf("cannot start %s: %w", what, err)
}

// replyFault turns the error_stage of a reply back into the error it stands for, or nil when the
// stage describes the candidate.
func replyFault(stage, reason string) error {
	reason = strings.TrimPrefix(reason, ErrInfra.Error()+": ")
	switch stage {
	case infraStage:
		return infraf("%s", reason)
	case setupStage:
		return setupf("%s", strings.TrimPrefix(reason, ErrSetup.Error()+": "))
	}
	return nil
}

// ControlFault says what is wrong with a result of the baseline, or nil when the baseline can be compared with.
// A baseline that does not build or gives wrong results is a fault of the setup, such as the problem spec of
// another operator. A lack of memory and a time limit on a busy host can pass.
func ControlFault(caseID int, r MeasureResult) error {
	var what, diag string
	switch {
	case r.CompileOK != nil && !*r.CompileOK:
		what, diag = "compile", r.CompileStderr
	case r.SanitizerPassed != nil && !*r.SanitizerPassed:
		what, diag = "sanitizer", r.SanitizerStderr
	case !r.Correct:
		what, diag = "correctness check", r.CheckStderr
	default:
		return nil
	}
	fault := setupf
	if r.TimedOut || strings.HasSuffix(r.ErrorStage, "_oom") {
		fault = infraf
	}
	return fault("control failed %s on case=%d: %s", what, caseID, diag)
}

const maxErrTail = 4096

// tailDiag keeps the end of subprocess output for use inside error messages.
func tailDiag(b []byte) string {
	s := stripProfilerChatter(string(b))
	if len(s) > maxErrTail {
		return "...[truncated]\n" + verify.ClipTail(s, maxErrTail)
	}
	return s
}
