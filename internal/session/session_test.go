package session

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestSessionRuntimeLauncherSnapshotAndSandboxHook(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	ws := filepath.Join(dir, "ws")
	ref := filepath.Join(dir, "ref.py")
	if err := os.WriteFile(ref, []byte("def run(x):\n    return x + 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	staged := PrestageWorkspaceBaseline(ws, ref)
	snap, oversized := BuildWorkerSessionSnapshot(ws, search.CampaignNextView{
		Campaign:      "c1",
		Arch:          "sm_89",
		ObjectiveMode: "geomean",
		Parent:        search.CampaignParent{ID: "root", SourcePath: ref},
	}, staged, 0, 1, nil, "")
	if oversized || !strings.Contains(snap, "PRIMARY 1-turn Action Fusion") {
		t.Fatalf("unexpected snapshot (oversized=%v):\n%s", oversized, snap)
	}

	l := NewLauncher(time.Second)
	l.Service = &search.CampaignService{Root: dir, WorkerCmd: []string{"/bin/karsi"}}
	l.Campaign = "c1"
	l.Workspace = ws
	l.Agent = "claude"
	l.Snapshot = snap
	cmd, err := l.Command(filepath.Join(dir, "mcp.json"))
	if err != nil {
		t.Fatalf("Launcher.Command: %v", err)
	}
	if !strings.Contains(strings.Join(cmd, " "), "--mcp-config=") {
		t.Fatalf("expected --mcp-config in claude command: %v", cmd)
	}

	rawHook, _ := json.Marshal(map[string]any{
		"hook_event_name": "PreToolUse",
		"tool_name":       "Read",
		"cwd":             ws,
		"tool_input":      map[string]any{"file_path": filepath.Join(dir, "outside.py")},
	})
	dec, handled := EvaluateCampaignHookInput(rawHook, ws, dir)
	if !handled || dec == nil {
		t.Fatalf("expected outside read denied by PreToolUse hook, got handled=%v dec=%v", handled, dec)
	}
}
