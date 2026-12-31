package main

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestForcedToolPolicyReconcilesPromptAndSystemPrompt(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	l := &agentLauncher{
		service:    &search.CampaignService{Root: dir, WorkerCmd: []string{"/bin/karsi"}},
		campaign:   "camp-forced",
		workspace:  dir,
		agent:      "claude",
		toolPolicy: "forced",
		allowShell: false,
	}
	p := l.prompt()
	if strings.Contains(p, "submit Turn 1 directly without calling Read") {
		t.Fatalf("forced prompt still instructs Turn 1 direct submit:\n%s", p)
	}
	if strings.Contains(p, "CLI `profile --backend auto`") {
		t.Fatalf("allowShell=false forced prompt still suggests CLI profile:\n%s", p)
	}
	if !strings.Contains(p, "Tool & Verifier Policy (FORCED)") {
		t.Fatalf("forced prompt missing FORCED policy block:\n%s", p)
	}

	cmd, err := l.command(filepath.Join(dir, "mcp.json"))
	if err != nil {
		t.Fatalf("l.command: %v", err)
	}
	joined := strings.Join(cmd, "\n")
	if strings.Contains(joined, "call campaign_submit directly on Turn 1") {
		t.Fatalf("forced claude --system-prompt contradicts forced policy:\n%s", joined)
	}

	// Default on_demand keeps fast Turn-1 direct submit guidance.
	lOnDemand := *l
	lOnDemand.toolPolicy = "on_demand"
	if !strings.Contains(lOnDemand.prompt(), "submit Turn 1 directly") {
		t.Fatalf("on_demand prompt lost Turn-1 direct submit guidance")
	}
}
