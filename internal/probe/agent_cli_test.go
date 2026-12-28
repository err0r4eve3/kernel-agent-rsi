package probe

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestCheckAgentCLIReadinessZeroToken(t *testing.T) {
	defer func(d time.Duration) { agentCLIProbeTimeout = d }(agentCLIProbeTimeout)
	agentCLIProbeTimeout = time.Minute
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

	// Bare settings.json / config.toml / *_BASE_URL must NOT count as auth credentials.
	fakeHome := t.TempDir()
	_ = os.MkdirAll(filepath.Join(fakeHome, ".claude"), 0o755)
	_ = os.MkdirAll(filepath.Join(fakeHome, ".codex"), 0o755)
	_ = os.WriteFile(filepath.Join(fakeHome, ".claude", "settings.json"), []byte(`{"theme":"dark"}`), 0o644)
	_ = os.WriteFile(filepath.Join(fakeHome, ".codex", "config.toml"), []byte("sandbox_mode = \"workspace-write\"\n"), 0o644)
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("ANTHROPIC_AUTH_TOKEN", "")
	t.Setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:4000")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OPENAI_BASE_URL", "http://127.0.0.1:4000")
	if hasAgentAuthHint("claude", fakeHome) {
		t.Fatal("bare settings.json + ANTHROPIC_BASE_URL must not report claude auth ready")
	}
	if hasAgentAuthHint("codex", fakeHome) {
		t.Fatal("preferences-only config.toml + OPENAI_BASE_URL must not report codex auth ready")
	}
	// Real credential files pass.
	_ = os.WriteFile(filepath.Join(fakeHome, ".claude", ".credentials.json"), []byte(`{"token":"x"}`), 0o600)
	_ = os.WriteFile(filepath.Join(fakeHome, ".codex", "auth.json"), []byte(`{"OPENAI_API_KEY":"x"}`), 0o600)
	if !hasAgentAuthHint("claude", fakeHome) || !hasAgentAuthHint("codex", fakeHome) {
		t.Fatal("expected credential files to report auth ready")
	}
}
