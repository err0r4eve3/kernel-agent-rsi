package proc

import (
	"os/exec"
	"runtime"
	"syscall"
)

// bindToParent makes the kernel kill cmd when this process dies. It covers the time between the start of cmd
// and the moment the watchdog knows its process group. The kernel ties the signal to the thread that starts
// cmd, so the caller keeps that thread until cmd has ended and then calls release.
func bindToParent(cmd *exec.Cmd) (release func()) {
	runtime.LockOSThread()
	cmd.SysProcAttr.Pdeathsig = syscall.SIGKILL
	return runtime.UnlockOSThread
}
