package probe

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestCheckAgentCLIReadinessZeroToken(t *testing.T) {
	binDir := t.TempDir()
	fakeBin := filepath.Join(binDir, "fake-agent")
	if err := os.WriteFile(fakeBin, []byte("#!/bin/sh\necho fake-1.0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir)
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OPENAI_BASE_URL", "")
	t.Setenv("HOME", t.TempDir())

	got := CheckAgentCLIReadiness(context.Background(), []string{"fake-agent", "codex", "nonexistent-cli"})
	if !got["fake-agent"] {
		t.Fatalf("expected fake-agent ready, got %+v", got)
	}
	if got["codex"] {
		t.Fatalf("expected codex unready without auth or binary, got %+v", got)
	}
	if got["nonexistent-cli"] {
		t.Fatalf("expected nonexistent-cli unready, got %+v", got)
	}
}
