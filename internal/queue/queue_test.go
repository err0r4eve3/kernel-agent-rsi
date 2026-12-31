package queue

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSingleGPUQueueFIFOExclusiveAndCancel(t *testing.T) {
	q, err := Open(t.TempDir())
	if err != nil {
		t.Fatalf("queue.Open: %v", err)
	}
	logFile := filepath.Join(t.TempDir(), "events.log")

	makeCmd := func(name string, sleepSec string) []string {
		script := "echo START:" + name + " >> '" + logFile + "'; sleep " + sleepSec + "; echo END:" + name + " >> '" + logFile + "'"
		return []string{"/bin/sh", "-c", script}
	}

	if _, err := q.Enqueue(EnqueueRequest{ID: "j1", Command: makeCmd("j1", "0.15")}); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Enqueue(EnqueueRequest{ID: "j2", Command: makeCmd("j2", "0.15")}); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Enqueue(EnqueueRequest{ID: "j3", Command: makeCmd("j3", "0.05")}); err != nil {
		t.Fatal(err)
	}

	// Cancel j2 while still queued.
	if err := q.Cancel("j2"); err != nil {
		t.Fatalf("cancel j2: %v", err)
	}

	// First tick starts j1 only (single-writer guarantee).
	st, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	if st.RunningCount != 1 || st.QueuedCount != 1 || st.CanceledCount != 1 {
		t.Fatalf("unexpected status after first tick: %+v", st)
	}

	// Must refuse canceling RUNNING job.
	if err := q.Cancel("j1"); err == nil {
		t.Fatalf("expected error canceling RUNNING job")
	}

	// Drain to completion.
	done, err := q.Drain(10*time.Second, 25*time.Millisecond)
	if err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if done.RunningCount != 0 || done.QueuedCount != 0 || done.DoneCount != 2 || done.CanceledCount != 1 {
		t.Fatalf("unexpected final status: %+v", done)
	}

	// Assert strict FIFO non-overlapping execution: START:j1, END:j1, START:j3, END:j3.
	b, err := os.ReadFile(logFile)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Fields(strings.TrimSpace(string(b)))
	want := []string{"START:j1", "END:j1", "START:j3", "END:j3"}
	if strings.Join(lines, ",") != strings.Join(want, ",") {
		t.Fatalf("expected strict FIFO exclusive execution %v, got %v", want, lines)
	}
}

func TestQueueTickFailsStalePreparedAndPreservesCorruptFile(t *testing.T) {
	dir := t.TempDir()
	q, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	// Seed a RUNNING job whose attempt dir is in PREPARED state (run-spec.json exists, no pid/exit_code).
	attemptDir := filepath.Join(dir, "attempt-stale")
	if err := os.MkdirAll(attemptDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(attemptDir, "run-spec.json"), []byte(`{"schema":"kernel-agent-rsi-run/v1","transport":"local","command":["/bin/true"]}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := q.withLock(func(jobs *[]Job) error {
		*jobs = append(*jobs, Job{
			ID:         "stale-1",
			State:      StateRunning,
			AttemptDir: attemptDir,
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	st, err := q.Tick()
	if err != nil {
		t.Fatalf("Tick: %v", err)
	}
	if st.RunningCount != 0 || st.DoneCount != 1 {
		t.Fatalf("expected stale PREPARED job marked FAILED, got %+v", st)
	}
	if len(st.Jobs) != 1 || st.Jobs[0].ID != "stale-1" || st.Jobs[0].State != StateFailed {
		t.Fatalf("expected stale-1 state=%q, got %+v", StateFailed, st.Jobs)
	}

	// Corrupt queue.json must cause error rather than silent wipe.
	badDir := t.TempDir()
	qBad, err := Open(badDir)
	if err != nil {
		t.Fatal(err)
	}
	qPath := filepath.Join(badDir, "queue.json")
	if err := os.WriteFile(qPath, []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := qBad.Tick(); err == nil {
		t.Fatalf("expected Tick to fail on corrupt queue.json")
	}
	raw, _ := os.ReadFile(qPath)
	if string(raw) != "{corrupt" {
		t.Fatalf("corrupt queue.json must not be overwritten, got %q", string(raw))
	}
}

func TestQueueSSHWritesPIDInRemoteDirAndRunsSequentially(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "shim")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "ssh"), []byte("#!/bin/sh\nexec sh -c \"$3\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "scp"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	oldPath := os.Getenv("PATH")
	t.Setenv("PATH", binDir+":"+oldPath)
	oldWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	loginDir := filepath.Join(tmp, "login")
	if err := os.MkdirAll(loginDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(loginDir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(oldWD) })

	q, err := Open(filepath.Join(tmp, "q"))
	if err != nil {
		t.Fatal(err)
	}
	remA := filepath.Join(tmp, "rem-a")
	remB := filepath.Join(tmp, "rem-b")
	for _, spec := range []struct{ id, dir string }{{"a", remA}, {"b", remB}} {
		if _, err := q.Enqueue(EnqueueRequest{
			ID:        spec.id,
			Command:   []string{"sh", "-c", "touch active && sleep 1 && rm -f active"},
			Transport: "ssh",
			SSHHost:   "dummy",
			RemoteDir: spec.dir,
		}); err != nil {
			t.Fatal(err)
		}
	}
	st1, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	if st1.RunningCount != 1 || st1.QueuedCount != 1 {
		t.Fatalf("tick1 expected 1 running / 1 queued, got %+v", st1)
	}
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(15 * time.Millisecond) {
		if _, err := os.Stat(filepath.Join(remA, "job.pid")); err == nil {
			break
		}
	}
	st2, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	if st2.RunningCount != 1 || st2.QueuedCount != 1 {
		t.Fatalf("tick2 must keep job a running and job b queued, got %+v", st2)
	}
	if _, err := os.Stat(filepath.Join(loginDir, "job.pid")); !os.IsNotExist(err) {
		t.Fatalf("job.pid must not be written in login directory, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(remA, "job.pid")); err != nil {
		t.Fatalf("expected job.pid inside remote dir %s: %v", remA, err)
	}
	if _, err := os.Stat(filepath.Join(remB, "active")); !os.IsNotExist(err) {
		t.Fatalf("job b must not start while job a is running")
	}
	if _, err := q.Drain(5*time.Second, 25*time.Millisecond); err != nil {
		t.Fatalf("Drain: %v", err)
	}
}

func TestQueueKeepsTheReasonOfAFailedStart(t *testing.T) {
	t.Parallel()
	q, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	job, err := q.Enqueue(EnqueueRequest{ID: "a", Command: []string{"/bin/true"}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(job.AttemptDir, "job.log"), 0o755); err != nil { // the log cannot be opened
		t.Fatal(err)
	}
	st, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	if got := st.Jobs[0]; got.State != StateFailed || !strings.Contains(got.Error, "job.log") {
		t.Fatalf("job = %+v, want a failed start that names job.log", got)
	}
}
