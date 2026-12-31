//go:build !linux

package proc

import "os/exec"

// bindToParent has no equivalent outside Linux: a child whose parent is killed before the watchdog knows its
// process group keeps running.
func bindToParent(*exec.Cmd) (release func()) { return func() {} }
