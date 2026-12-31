package proc

import (
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

// guardScript reads the target pgid first, then kills the group unless a second line arrives before EOF.
// The shell starts before the guarded child, so only the write of the pgid is left to do after that start;
// bindToParent covers a parent that is killed before this write.
const guardScript = `read -r pgid && [ -n "$pgid" ] || exit 0; read -r _ || kill -9 -"$pgid" 2>/dev/null`

func prepareGuard() (arm func(pgid int) func(), abort func()) {
	r, w, err := os.Pipe()
	if err != nil {
		return func(int) func() { return func() {} }, func() {}
	}
	cmd := exec.Command("/bin/sh", "-c", guardScript, "karsi-guard")
	cmd.Stdin = r
	cmd.Env = []string{} // the guard needs nothing, least of all credentials
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		_ = r.Close()
		_ = w.Close()
		return func(int) func() { return func() {} }, func() {}
	}
	_ = r.Close()
	abort = func() {
		_ = w.Close()
		_ = cmd.Wait()
	}
	arm = func(pgid int) func() {
		if pgid <= 0 {
			abort()
			return func() {}
		}
		if _, werr := w.Write([]byte(strconv.Itoa(pgid) + "\n")); werr != nil {
			abort()
			return func() {}
		}
		return func() {
			_, _ = w.Write([]byte("\n"))
			_ = w.Close()
			_ = cmd.Wait()
		}
	}
	return arm, abort
}

// GuardGroup starts a tiny watchdog that SIGKILLs the process group pgid if this process
// dies before release is called. It works on Linux and macOS alike; a descendant that
// leaves the group (setsid) escapes it. A watchdog that cannot start is skipped.
func GuardGroup(pgid int) (release func()) {
	arm, _ := prepareGuard()
	return arm(pgid)
}
