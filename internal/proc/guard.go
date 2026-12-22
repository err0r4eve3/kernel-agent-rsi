package proc

import (
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

// guardScript kills the group "$1" unless a line arrives on stdin before EOF.
// EOF without a line means the guarding process died, even by SIGKILL.
const guardScript = `read -r _ || kill -9 -"$1" 2>/dev/null`

// GuardGroup starts a tiny watchdog that SIGKILLs the process group pgid if this process
// dies before release is called. It works on Linux and macOS alike; a descendant that
// leaves the group (setsid) escapes it. A watchdog that cannot start is skipped.
func GuardGroup(pgid int) (release func()) {
	r, w, err := os.Pipe()
	if err != nil {
		return func() {}
	}
	defer r.Close()
	cmd := exec.Command("/bin/sh", "-c", guardScript, "karsi-guard", strconv.Itoa(pgid))
	cmd.Stdin = r
	cmd.Env = []string{} // the guard needs nothing, least of all credentials
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		_ = w.Close()
		return func() {}
	}
	return func() {
		_, _ = w.Write([]byte("\n"))
		_ = w.Close()
		_ = cmd.Wait()
	}
}
