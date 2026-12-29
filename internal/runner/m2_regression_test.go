package runner

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestN238_KillSkipsCompletedAttemptWithReusedPID(t *testing.T) {
	tmp := t.TempDir()
	// Spawn an unrelated live process whose PID we write into a completed attempt's job.pid.
	unrelated := exec.Command("sleep", "30")
	if err := unrelated.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = unrelated.Process.Kill()
		_ = unrelated.Wait()
	}()

	attempt := filepath.Join(tmp, "att-done")
	if _, err := Prepare(attempt, "job-done", []string{"true"}, nil, nil, "local", "", "", ""); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(attempt, "exit_code"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(attempt, "job.pid"), []byte(strconv.Itoa(unrelated.Process.Pid)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := Kill(attempt); err != nil {
		t.Fatalf("Kill on completed attempt failed: %v", err)
	}
	time.Sleep(50 * time.Millisecond)
	if err := syscall.Kill(unrelated.Process.Pid, 0); err != nil {
		t.Fatalf("Kill on completed attempt killed unrelated live PID %d: %v", unrelated.Process.Pid, err)
	}
}

func TestN239_SSHStartGuardsRunningAndCleansStaleOutputsOnReusedRemoteDir(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "ssh"), []byte("#!/bin/sh\nshift\nif [ \"$1\" = \"--\" ]; then shift; fi\nhost=\"$1\"; shift\nexec sh -c \"$*\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "scp"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	remDir := filepath.Join(tmp, "remote")
	if err := os.MkdirAll(remDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Live remote process must block Start in the same RemoteDir.
	live := exec.Command("sleep", "30")
	if err := live.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = live.Process.Kill()
		_ = live.Wait()
	}()
	_ = os.WriteFile(filepath.Join(remDir, "job.pid"), []byte(strconv.Itoa(live.Process.Pid)+"\n"), 0o644)

	att1 := filepath.Join(tmp, "att1")
	if _, err := Prepare(att1, "j1", []string{"sh", "-c", "echo ok > out.txt"}, nil, []string{"out.txt"}, "ssh", "dummy", remDir, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := Start(att1); err == nil || !strings.Contains(err.Error(), "already running") {
		t.Fatalf("expected Start to reject running RemoteDir, got %v", err)
	}

	// 2. After the previous job exited, stale output & exit_code in RemoteDir must be cleaned
	// before starting the new job, and duplicate Start on the same attempt must be rejected.
	_ = live.Process.Kill()
	_ = live.Wait()
	_ = os.WriteFile(filepath.Join(remDir, "out.txt"), []byte("stale-output"), 0o644)
	_ = os.WriteFile(filepath.Join(remDir, "exit_code"), []byte("0\n"), 0o644)

	att2 := filepath.Join(tmp, "att2")
	// Command exits 0 WITHOUT writing out.txt.
	if _, err := Prepare(att2, "j2", []string{"true"}, nil, []string{"out.txt"}, "ssh", "dummy", remDir, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := Start(att2); err != nil {
		t.Fatalf("Start att2 failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(remDir, "out.txt")); !os.IsNotExist(err) {
		t.Fatalf("stale out.txt survived Start on reused RemoteDir (err=%v)", err)
	}
	if _, err := Start(att2); err == nil {
		t.Fatalf("duplicate Start on same SSH attempt must fail")
	}
}
