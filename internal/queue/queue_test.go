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
