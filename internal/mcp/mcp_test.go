package mcp

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func buildCLIBin(t *testing.T, root string) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "kernel-agent-rsi")
	cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build CLI failed: %v\n%s", err, string(out))
	}
	return bin
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("could not find repo root")
		}
		dir = parent
	}
}

func TestMCPStdioRoundtrip(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	st, err := memory.Open(t.TempDir(), client)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	q, err := queue.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-42",
		Verdict: "GAIN",
		Summary: "Register blocking cut shared memory bank conflicts",
	}); err != nil {
		t.Fatal(err)
	}

	root := repoRoot(t)
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.json")
	cand := filepath.Join(tmp, "cand.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	_ = os.WriteFile(cand, []byte(`{"latency_us": 80.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	cliBin := buildCLIBin(t, root)
	ar := &adapter.Runner{
		BridgeCmd: []string{cliBin, "adapter-synthetic"},
	}

	srv := &Server{Memory: st, Verifier: client, Queue: q, Adapter: ar}
	screenReq, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      9,
		"method":  "tools/call",
		"params": map[string]any{
			"name": "screen",
			"arguments": map[string]any{
				"control_path":   ctrl,
				"candidate_path": cand,
				"cases":          []int{1, 2, 3},
				"cache_file":     filepath.Join(tmp, "cache.json"),
			},
		},
	})
	reqs := []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"note_write","arguments":{"slug":"bad","content":"---\nverified: 2026-12-21\nsources: [ep-missing]\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"note_write","arguments":{"slug":"regblock","content":"---\nverified: 2026-12-21\nsources: [ep-42]\n---\n# Reg Blocking\nCut bank conflicts.\n"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"recall","arguments":{"query":"bank conflicts"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"queue_status","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"memory","content":"---\nverified: 2026-12-21\nsources: [ep-fake]\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"kernel","content":"import subprocess\n"}}}`,
		string(screenReq),
	}

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(strings.Join(reqs, "\n")+"\n"), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 9 {
		t.Fatalf("expected 9 responses (notification skipped), got %d: %s", len(lines), out.String())
	}

	var rBad, rGood, rRecall, rQueue, rLintMem, rLintKrn, rScreen map[string]any
	_ = json.Unmarshal([]byte(lines[2]), &rBad)
	_ = json.Unmarshal([]byte(lines[3]), &rGood)
	_ = json.Unmarshal([]byte(lines[4]), &rRecall)
	_ = json.Unmarshal([]byte(lines[5]), &rQueue)
	_ = json.Unmarshal([]byte(lines[6]), &rLintMem)
	_ = json.Unmarshal([]byte(lines[7]), &rLintKrn)
	_ = json.Unmarshal([]byte(lines[8]), &rScreen)

	if rBad["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected bad note_write blocked: %v", rBad)
	}
	if rGood["result"].(map[string]any)["isError"] != false {
		t.Fatalf("expected good note_write accepted: %v", rGood)
	}
	recallText := rRecall["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(recallText, "ep-42") || !strings.Contains(recallText, "Register blocking") {
		t.Fatalf("expected recall with L2 excerpt, got %s", recallText)
	}
	qText := rQueue["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(qText, `"queued_count":0`) {
		t.Fatalf("unexpected queue_status: %s", qText)
	}
	if rLintMem["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected MCP lint memory to catch ep-fake: %v", rLintMem)
	}
	if rLintKrn["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected MCP lint kernel to catch KP01: %v", rLintKrn)
	}
	scrText := rScreen["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(scrText, `"stage_reached":"T1"`) || !strings.Contains(scrText, `"t1_early_stopped":1`) {
		t.Fatalf("expected MCP screen to early-stop slow candidate at T1: %s", scrText)
	}
}
