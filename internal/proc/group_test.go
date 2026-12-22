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
	mark := filepath.Join(t.TempDir(), "cleaned")
	_, err := RunIsolated(context.Background(), RunOptions{
		Command:   []string{"/bin/sh", "-c", "trap 'echo x > " + mark + "; exit 1' TERM; sleep 10 & wait"},
		Timeout:   500 * time.Millisecond,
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
	start := time.Now()
	_, _ = RunIsolated(context.Background(), RunOptions{
		Command:   []string{"/bin/sh", "-c", "trap '' TERM; sleep 10"},
		Timeout:   200 * time.Millisecond,
		TermGrace: 500 * time.Millisecond,
	})
	if d := time.Since(start); d > 3*time.Second {
		t.Fatalf("returned after %v", d)
	}
}

func TestMissingCommandIsStartError(t *testing.T) {
	_, err := RunIsolated(context.Background(), RunOptions{Command: []string{"/nonexistent/x"}})
	var se *StartError
	if !errors.As(err, &se) || !strings.Contains(err.Error(), "nonexistent") {
		t.Fatalf("err=%v", err)
	}
}
