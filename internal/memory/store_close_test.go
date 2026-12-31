package memory

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestStoreCloseReapsOwnedVerifierAndPreservesBorrowedVerifier(t *testing.T) {
	realBin, err := verify.DiscoverBinary("")
	if err != nil {
		t.Fatalf("DiscoverBinary: %v", err)
	}
	tmp := t.TempDir()
	pidLog := filepath.Join(tmp, "pids.txt")
	wrapper := filepath.Join(tmp, "karsi-verify-wrap.sh")
	script := fmt.Sprintf("#!/bin/sh\necho $$ >> %q\nexec %q \"$@\"\n", pidLog, realBin)
	if err := os.WriteFile(wrapper, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KARSI_VERIFY_BIN", wrapper)

	lastPID := func() int {
		t.Helper()
		b, err := os.ReadFile(pidLog)
		if err != nil {
			t.Fatalf("read pidLog: %v", err)
		}
		lines := strings.Fields(string(b))
		if len(lines) == 0 {
			t.Fatal("expected spawned karsi-verify pid recorded")
		}
		pid, err := strconv.Atoi(lines[len(lines)-1])
		if err != nil || pid <= 0 {
			t.Fatalf("invalid pid %q: %v", lines[len(lines)-1], err)
		}
		return pid
	}

	stOwned, err := Open(filepath.Join(tmp, "mem-owned"), nil)
	if err != nil {
		t.Fatalf("Open(nil verifier): %v", err)
	}
	if _, err := stOwned.Verifier.LintKernel("def run(x):\n    return x\n", nil); err != nil {
		t.Fatalf("LintKernel before Close: %v", err)
	}
	ownedPID := lastPID()
	if err := syscall.Kill(ownedPID, 0); err != nil {
		t.Fatalf("expected owned karsi-verify pid %d alive before Close: %v", ownedPID, err)
	}
	if err := stOwned.Close(); err != nil {
		t.Fatalf("stOwned.Close: %v", err)
	}
	if err := syscall.Kill(ownedPID, 0); !errors.Is(err, syscall.ESRCH) {
		t.Fatalf("expected owned karsi-verify pid %d reaped (ESRCH) after Store.Close(), got %v", ownedPID, err)
	}

	borrowed, err := verify.NewClient(wrapper)
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer borrowed.Close()
	if _, err := borrowed.LintKernel("def run(x):\n    return x\n", nil); err != nil {
		t.Fatalf("borrowed LintKernel: %v", err)
	}
	borrowedPID := lastPID()

	stBorrowed, err := Open(filepath.Join(tmp, "mem-borrowed"), borrowed)
	if err != nil {
		t.Fatalf("Open(borrowed verifier): %v", err)
	}
	if err := stBorrowed.Close(); err != nil {
		t.Fatalf("stBorrowed.Close: %v", err)
	}
	if err := syscall.Kill(borrowedPID, 0); err != nil {
		t.Fatalf("expected borrowed karsi-verify pid %d still alive after Store.Close(), got %v", borrowedPID, err)
	}
}
