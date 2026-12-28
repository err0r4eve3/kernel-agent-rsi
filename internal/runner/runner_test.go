package runner

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestCopyDirToRemoteClosesPipeOnEarlySSHExit(t *testing.T) {
	bin, src := t.TempDir(), t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "ssh"), []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	if err := os.WriteFile(filepath.Join(src, "data"), make([]byte, 4<<20), 0o600); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- copyDirToRemote("unused", src, "remote dir") }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("expected transport failure")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("tar blocked after ssh exited")
	}
}

func TestRunnerPrepareStartFollowCollectAndEmptyExitCode(t *testing.T) {
	tmp := t.TempDir()
	inFile := filepath.Join(tmp, "input.txt")
	if err := os.WriteFile(inFile, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}

	attempt := filepath.Join(tmp, "att1")
	if _, err := Prepare(
		attempt,
		"job-1",
		[]string{"/bin/sh", "-c", "cp input.txt out.txt; sleep 0.05"},
		map[string]string{"input.txt": inFile},
		[]string{"out.txt"},
		"local", "", "", "",
	); err != nil {
		t.Fatalf("Prepare: %v", err)
	}
	if _, err := Start(attempt); err != nil {
		t.Fatalf("Start: %v", err)
	}
	st, err := follow(attempt, 5*time.Second, 20*time.Millisecond)
	if err != nil || st.State != "SUCCEEDED" {
		t.Fatalf("Follow failed: st=%+v err=%v", st, err)
	}
	dest := filepath.Join(tmp, "collected")
	sum, err := Collect(attempt, dest)
	if err != nil || !sum.Verified {
		t.Fatalf("Collect failed: sum=%+v err=%v", sum, err)
	}

	// Empty exit_code file must never be misread as exit 0 / SUCCEEDED.
	emptyAtt := filepath.Join(tmp, "att-empty")
	if _, err := Prepare(emptyAtt, "job-empty", []string{"true"}, nil, nil, "local", "", "", ""); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(emptyAtt, "exit_code"), []byte(""), 0o644); err != nil {
		t.Fatal(err)
	}
	st2, err := Status(emptyAtt)
	if err != nil || st2.State != "EXITED_WITHOUT_CODE" {
		t.Fatalf("expected EXITED_WITHOUT_CODE for empty exit_code, got %+v err=%v", st2, err)
	}
}

func TestStatusNeverLosesAJobThatEndsWhileItLooks(t *testing.T) {
	for i := range 60 {
		attempt := filepath.Join(t.TempDir(), strconv.Itoa(i))
		if _, err := Prepare(attempt, "job", []string{"true"}, nil, nil, "local", "", "", ""); err != nil {
			t.Fatal(err)
		}
		if _, err := Start(attempt); err != nil {
			t.Fatal(err)
		}
		if st, err := follow(attempt, 10*time.Second, time.Microsecond); err != nil || st.State != "SUCCEEDED" {
			t.Fatalf("job %d: %+v %v", i, st, err)
		}
	}
}

func TestRunnerKillCleansProcessGroup(t *testing.T) {
	tmp := t.TempDir()
	childPIDFile := filepath.Join(tmp, "grandchild.pid")
	attempt := filepath.Join(tmp, "att-kill")
	cmd := "sleep 30 & echo $! > " + childPIDFile + "; wait"
	if _, err := Prepare(attempt, "job-kill", []string{"/bin/sh", "-c", cmd}, nil, nil, "local", "", "", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := Start(attempt); err != nil {
		t.Fatal(err)
	}
	// Wait briefly for grandchild PID file.
	var gpid int
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if b, err := os.ReadFile(childPIDFile); err == nil {
			if n, conv := strconv.Atoi(strings.TrimSpace(string(b))); conv == nil && n > 0 {
				gpid = n
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	if gpid == 0 {
		t.Fatal("grandchild PID file was not created")
	}
	if err := Kill(attempt); err != nil {
		t.Fatalf("Kill failed: %v", err)
	}
	time.Sleep(80 * time.Millisecond)
	if err := syscall.Kill(gpid, 0); err == nil {
		_ = syscall.Kill(gpid, syscall.SIGKILL)
		t.Fatalf("grandchild pid %d survived runner.Kill", gpid)
	}
}
