package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestCampaignLauncherConsumesPromotedLiveHarnessSurface(t *testing.T) {
	root := t.TempDir()
	liveDir := harness.LiveHarnessDir(root)
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "campaign_prompt.md"),
		[]byte("Evolved prompt for {campaign} using {worker_bin} under {root}."), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "brief.md"),
		[]byte("Always run ablate before multi-stage rewrite."), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "hooks.json"),
		[]byte(`{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo evolved-stop-guard","timeout":5}]}]}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	l := &agentLauncher{
		service:  &search.CampaignService{Root: root, WorkerCmd: []string{"/usr/local/bin/kernel-agent-rsi"}},
		campaign: "mla-decode",
		agent:    "claude",
	}
	p := l.prompt()
	if !strings.Contains(p, "Evolved prompt for mla-decode using /usr/local/bin/kernel-agent-rsi") {
		t.Fatalf("launcher did not read promoted campaign_prompt.md:\n%s", p)
	}
	if !strings.Contains(p, "Always run ablate before multi-stage rewrite.") {
		t.Fatalf("launcher did not read promoted brief.md:\n%s", p)
	}
	cmd, err := l.command(filepath.Join(root, "mcp.json"))
	if err != nil {
		t.Fatalf("l.command: %v", err)
	}
	joined := strings.Join(cmd, " ")
	if !strings.Contains(joined, "evolved-stop-guard") {
		t.Fatalf("claude command settings missing promoted hooks.json Stop hook:\n%s", joined)
	}
}
