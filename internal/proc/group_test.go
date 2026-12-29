package proc

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestTermGraceLetsChildCleanUp(t *testing.T) {
	t.Parallel()
	mark := filepath.Join(t.TempDir(), "cleaned")
	_, err := RunIsolated(context.Background(), RunOptions{
		Command:   []string{"/bin/sh", "-c", "trap 'echo x > " + mark + "; exit 1' TERM; sleep 10 & wait"},
		Timeout:   150 * time.Millisecond,
		TermGrace: 2 * time.Second,
	})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err=%v", err)
	}
	if _, err := os.Stat(mark); err != nil {
		t.Fatal("child got no SIGTERM")
	}
}

func TestTermGraceEndsInSIGKILL(t *testing.T) {
	t.Parallel()
	mark := filepath.Join(t.TempDir(), "saw_term")
	start := time.Now()
	_, err := RunIsolated(context.Background(), RunOptions{
		Command:   []string{"/bin/sh", "-c", "trap 'echo got_term > " + mark + "' TERM; while true; do sleep 0.05; done"},
		Timeout:   100 * time.Millisecond,
		TermGrace: 200 * time.Millisecond,
	})
	d := time.Since(start)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded, got err=%v", err)
	}
	if _, statErr := os.Stat(mark); statErr != nil {
		t.Fatalf("expected child to receive SIGTERM before SIGKILL: %v", statErr)
	}
	if d < 250*time.Millisecond {
		t.Fatalf("returned too early (%v); SIGTERM grace period was not respected", d)
	}
	if d > 3*time.Second {
		t.Fatalf("returned after %v", d)
	}
}

func TestMissingCommandIsStartError(t *testing.T) {
	t.Parallel()
	_, err := RunIsolated(context.Background(), RunOptions{Command: []string{"/nonexistent/x"}})
	var se *StartError
	if !errors.As(err, &se) || !strings.Contains(err.Error(), "nonexistent") {
		t.Fatalf("err=%v", err)
	}
}
