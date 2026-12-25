package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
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
	if !strings.Contains(snap, "workloads.json") || !strings.Contains(snap, "surgical Edit") {
		t.Fatalf("expected Turn-1 snapshot to guide surgical Edit & skip workloads.json:\n%s", snap)
	}

	// Verify claude session env defaults & caller override respect.
	t.Setenv("MAX_THINKING_TOKENS", "")
	t.Setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "")
	l.maxThinkingTokens = 2048
	l.maxOutputTokens = 16384
	env := strings.Join(l.sessionEnv(), "\n")
	if !strings.Contains(env, "MAX_THINKING_TOKENS=2048") || !strings.Contains(env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384") {
		t.Fatalf("expected default claude token caps in sessionEnv, got %q", env)
	}
	t.Setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "4096")
	env2 := strings.Join(l.sessionEnv(), "\n")
	if strings.Contains(env2, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384") {
		t.Fatalf("expected caller CLAUDE_CODE_MAX_OUTPUT_TOKENS override to be respected, got %q", env2)
	}

	// Verify workspace parent resync on session resume preserves dirty draft in kernel.prev_session.py.
	dirtyDraft := []byte("# rejected draft s0009\n")
	championSrc := []byte("# champion s0007\n")
	champFile := filepath.Join(ws, "s0007.py")
	if err := os.WriteFile(staged, dirtyDraft, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(champFile, championSrc, 0o644); err != nil {
		t.Fatal(err)
	}
	syncWorkspaceParent(ws, staged, champFile)
	gotCur, _ := os.ReadFile(staged)
	gotBak, _ := os.ReadFile(filepath.Join(ws, "kernel.prev_session.py"))
	if string(gotCur) != string(championSrc) || string(gotBak) != string(dirtyDraft) {
		t.Fatalf("syncWorkspaceParent mismatch: cur=%q bak=%q", gotCur, gotBak)
	}
}

func TestAgentLauncherGPUIsolationAndMalformedToolFriction(t *testing.T) {
	t.Setenv("MACA_VISIBLE_DEVICES", "8")
	t.Setenv("LITELLM_API_KEY", "dummy-credential-for-unit-test")

	masked := strings.Join(agentGPUIsolationEnv(true), " ")
	if !strings.Contains(masked, "MACA_VISIBLE_DEVICES=-1") {
		t.Fatalf("missing MACA_VISIBLE_DEVICES=-1 in agentGPUIsolationEnv: %q", masked)
	}
	if len(agentGPUIsolationEnv(false)) != 0 {
		t.Fatalf("expected empty env when isolateAgentGPU=false")
	}

	root := t.TempDir()
	l := &agentLauncher{
		service:         &search.CampaignService{Root: root, WorkerCmd: []string{"/usr/local/bin/kernel-agent-rsi"}},
		campaign:        "c600-dense",
		agent:           "codex",
		isolateAgentGPU: true,
	}
	cmd, err := l.command(filepath.Join(root, "mcp.json"))
	if err != nil {
		t.Fatalf("codex l.command: %v", err)
	}
	joined := strings.Join(cmd, " ")
	if !strings.Contains(joined, `mcp_servers.kernel-agent-rsi.env.MACA_VISIBLE_DEVICES="8"`) {
		t.Fatalf("expected real MACA_VISIBLE_DEVICES forwarded to MCP server config:\n%s", joined)
	}

	for _, kv := range proc.ChildEnv(false, nil) {
		if strings.HasPrefix(kv, "LITELLM_API_KEY=") {
			t.Fatalf("eval child env must strip LITELLM_API_KEY")
		}
	}

	if !hasMalformedToolJSONEvent([]byte(`{"type":"error","message":"invalid_function_arguments"}`)) {
		t.Fatalf("expected malformed tool JSON event detected")
	}
	if hasMalformedToolJSONEvent([]byte(`{"type":"turn.completed"}`)) {
		t.Fatalf("unexpected malformed tool JSON false positive")
	}
}
