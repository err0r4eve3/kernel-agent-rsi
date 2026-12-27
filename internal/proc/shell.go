package proc

import (
	"strings"
	"syscall"
)

// ShellQuote returns s as one word of a POSIX shell.
func ShellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// PIDAlive reports whether this user can signal the process pid.
func PIDAlive(pid int) bool {
	return pid > 0 && syscall.Kill(pid, 0) == nil
}
