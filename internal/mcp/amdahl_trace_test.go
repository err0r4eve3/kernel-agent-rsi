package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAmdahlRankTraceFileAndRootSandbox(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	allowedDir := t.TempDir()
	outsideDir := t.TempDir()
	trace := `{"traceEvents":[
		{"name":"attn_k","cat":"kernel","ph":"X","ts":0,"dur":400,"pid":0,"tid":1},
		{"name":"norm_k","cat":"kernel","ph":"X","ts":410,"dur":100,"pid":0,"tid":1}
	]}`
	okPath := filepath.Join(allowedDir, "trace.json")
	badPath := filepath.Join(outsideDir, "secret_trace.json")
	if err := os.WriteFile(okPath, []byte(trace), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(badPath, []byte(trace), 0o644); err != nil {
		t.Fatal(err)
	}

	srv := &Server{Verifier: c, Roots: []string{allowedDir}}
	argsOK, _ := json.Marshal(map[string]any{
		"trace_file":   okPath,
		"total_budget": 20,
		"top_k":        2,
	})
	resOK := srv.toolAmdahlRank(argsOK)
	if resOK["isError"] == true {
		t.Fatalf("expected allowed trace_file success, got %+v", resOK)
	}
	txt := resOK["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(txt, "campaign_plan") || !strings.Contains(txt, "attn_k") {
		t.Fatalf("expected campaign_plan with attn_k, got %s", txt)
	}

	argsBad, _ := json.Marshal(map[string]any{"trace_file": badPath})
	resBad := srv.toolAmdahlRank(argsBad)
	if resBad["isError"] != true {
		t.Fatalf("expected outside trace_file rejected by Roots, got %+v", resBad)
	}
}
