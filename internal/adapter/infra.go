package adapter

import (
	"errors"
	"fmt"
)

// ErrInfra marks a broken evaluation environment (missing checker, failing control, dead worker).
// It says nothing about the candidate, so callers must not record it as a candidate verdict.
var ErrInfra = errors.New("evaluation infrastructure failure")

// infraStage is the error_stage value that carries ErrInfra across the bridge process boundary.
const infraStage = "infra"

func infraf(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrInfra}, args...)...)
}

const maxErrTail = 4096

// tailDiag keeps the end of subprocess output for use inside error messages.
func tailDiag(b []byte) string {
	if len(b) > maxErrTail {
		return "...[truncated]\n" + string(b[len(b)-maxErrTail:])
	}
	return string(b)
}
