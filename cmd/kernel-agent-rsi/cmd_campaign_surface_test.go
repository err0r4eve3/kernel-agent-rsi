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
	if !strings.Contains(joined, "--tools=Read,Edit,Write") || !strings.Contains(joined, "--disable-slash-commands") {
		t.Fatalf("expected slim built-in toolset by default on claude, got:\n%s", joined)
	}

	ws := t.TempDir()
	refFile := filepath.Join(ws, "reference.py")
	if err := os.WriteFile(refFile, []byte("import torch\nclass Model(torch.nn.Module):\n    pass\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	staged := prestageWorkspaceBaseline(ws, refFile)
	snap := buildSessionSnapshot(ws, search.CampaignNextView{
		Campaign:      "mla-decode",
		Arch:          "rx7900xtx-gfx1100",
		ObjectiveMode: "geomean",
		Parent:        search.CampaignParent{ID: "root", SourcePath: refFile},
		Workloads:     []string{"case 1: q bfloat16[1 32 128]; k_cache bfloat16[1 1024 2 128]"},
	}, staged)
	if !strings.Contains(snap, "./kernel.py") || !strings.Contains(snap, "class Model") || strings.Contains(snap, "NOTES.md") {
		t.Fatalf("unexpected Turn-1 snapshot:\n%s", snap)
	}
}
