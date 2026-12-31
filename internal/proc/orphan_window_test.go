package proc

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestGuardedChildDiesWithItsParentAtOnce lets the child kill its parent as its first action, so that the
// parent often dies before it can tell the watchdog which process group to kill.
func TestGuardedChildDiesWithItsParentAtOnce(t *testing.T) {
	if pidFile := os.Getenv("KARSI_TEST_ORPHAN_PIDFILE"); pidFile != "" {
		_, _ = RunIsolated(context.Background(), RunOptions{
			Command:      []string{"/bin/sh", "-c", `echo $$ > "$0"; kill -9 $PPID; exec sleep 30`, pidFile},
			GuardOrphans: true,
		})
		return
	}
	if runtime.GOOS != "linux" {
		t.Skip("only Linux can bind a child to its parent before the watchdog is ready")
	}
	for i := range 60 {
		pidFile := filepath.Join(t.TempDir(), "pid")
		cmd := exec.Command(os.Args[0], "-test.run=^TestGuardedChildDiesWithItsParentAtOnce$")
		cmd.Env = append(os.Environ(), "KARSI_TEST_ORPHAN_PIDFILE="+pidFile, "GOMAXPROCS=1")
		_ = cmd.Run()
		b, err := os.ReadFile(pidFile)
		pid, perr := strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil || perr != nil {
			t.Fatalf("run %d: child wrote no pid: %v %v", i, err, perr)
		}
		alive := true
		for end := time.Now().Add(3 * time.Second); alive && time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
			alive = !errors.Is(syscall.Kill(pid, 0), syscall.ESRCH)
		}
		if alive {
			_ = syscall.Kill(-pid, syscall.SIGKILL)
			t.Fatalf("run %d: child %d outlived its killed parent", i, pid)
		}
	}
}
