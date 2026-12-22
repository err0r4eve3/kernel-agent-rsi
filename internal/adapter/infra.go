package adapter

import "errors"

// ErrInfra marks a broken evaluation environment (missing checker, failing control, dead worker).
// It says nothing about the candidate, so callers must not record it as a candidate verdict.
var ErrInfra = errors.New("evaluation infrastructure failure")
