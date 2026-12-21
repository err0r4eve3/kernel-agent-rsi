package proc

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestRunIsolatedStdoutAndStdin(t *testing.T) {
	res, err := RunIsolated(context.Background(), RunOptions{
		Command: []string{"sh", "-c", "cat"},
		Stdin:   []byte("hello-proc"),
		Timeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("RunIsolated failed: %v", err)
	}
	if res.ExitCode != 0 {
		t.Fatalf("expected exit 0, got %d", res.ExitCode)
	}
	if strings.TrimSpace(string(res.Stdout)) != "hello-proc" {
		t.Fatalf("unexpected stdout: %q", string(res.Stdout))
	}
}

func TestRunIsolatedTimeoutKillsGroup(t *testing.T) {
	start := time.Now()
	_, err := RunIsolated(context.Background(), RunOptions{
		Command: []string{"sh", "-c", "sleep 30 & wait"},
		Timeout: 150 * time.Millisecond,
	})
	elapsed := time.Since(start)
	if err == nil {
		t.Fatalf("expected timeout error")
	}
	if !strings.Contains(err.Error(), "timed out/canceled") {
		t.Fatalf("unexpected error: %v", err)
	}
	if elapsed > 3*time.Second {
		t.Fatalf("process group kill took too long: %v", elapsed)
	}
}

func TestRunIsolatedNonZeroExit(t *testing.T) {
	res, err := RunIsolated(context.Background(), RunOptions{
		Command: []string{"sh", "-c", "echo boom >&2; exit 7"},
		Timeout: 5 * time.Second,
	})
	if err == nil {
		t.Fatalf("expected error for non-zero exit")
	}
	if res.ExitCode != 7 {
		t.Fatalf("expected exit 7, got %d", res.ExitCode)
	}
	if !strings.Contains(string(res.Stderr), "boom") {
		t.Fatalf("expected stderr 'boom', got %q", string(res.Stderr))
	}
}

func TestKillGroupNoopNonPositive(t *testing.T) {
	if err := KillGroup(0); err != nil {
		t.Fatalf("expected nil error for pid=0, got %v", err)
	}
	if err := KillGroup(-1); err != nil {
		t.Fatalf("expected nil error for pid=-1, got %v", err)
	}
}
