package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestMCPRejectsDependencyAndSandboxBypassGuards verifies the NeMo Gym v0.7.1 PR #7558
// invariant on our MCP exposure layer: callers cannot forge internal dependencies, invoke
// unlisted tools in Focused/NoFinish modes, or escape Server.Roots via injected path fields.
func TestMCPRejectsDependencyAndSandboxBypassGuards(t *testing.T) {
	root := t.TempDir()
	outsideDir := t.TempDir()
	outsideSecret := filepath.Join(outsideDir, "secret.cu")
	if err := os.WriteFile(outsideSecret, []byte("// private outside root\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	srv := newRootedServer(t, root)
	srv.Focused = true
	srv.NoFinish = true

	// 1. Unlisted non-focused tool calls must be rejected by Focused mode even when paths lie inside Server.Roots.
	insideValid := filepath.Join(root, "valid.cu")
	if err := os.WriteFile(insideValid, []byte("__global__ void k() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	screenArgs, _ := json.Marshal(map[string]any{
		"control_path":   insideValid,
		"candidate_path": filepath.Join(root, "out.cu"),
		"cases":          []int{1},
	})
	resUnlisted := srv.callTool("screen", screenArgs)
	if resUnlisted["isError"] != true {
		t.Fatalf("expected unlisted tool screen to be refused in Focused mode, got %v", resUnlisted)
	}
	resUnlistedBytes, _ := json.Marshal(resUnlisted)
	if !strings.Contains(string(resUnlistedBytes), "is off in this server") {
		t.Fatalf("expected Focused-mode refusal for screen, got %s", string(resUnlistedBytes))
	}

	// 2. Even when `path` lies INSIDE Server.Roots, injecting unregistered/forged parameters
	// (`roots`, `user`, `verifier`, `extra_field`) must be rejected across MCP tools (PR #7558).
	allSrv := newRootedServer(t, root)
	for _, tc := range []struct {
		tool string
		args map[string]any
	}{
		{"read_hashlines", map[string]any{"path": insideValid, "roots": []string{outsideDir}}},
		{"lint", map[string]any{"domain": "kernel", "content": "__global__ void k() {}", "verifier": "bypass"}},
		{"kb_search", map[string]any{"query": "warp", "current_user": "root"}},
	} {
		rawArgs, _ := json.Marshal(tc.args)
		res := allSrv.callTool(tc.tool, rawArgs)
		if res["isError"] != true {
			t.Fatalf("tool %s accepted unregistered parameter injection: %v", tc.tool, res)
		}
		resBytes, _ := json.Marshal(res)
		if !strings.Contains(string(resBytes), "unknown argument") {
			t.Fatalf("tool %s expected unknown argument rejection, got %s", tc.tool, string(resBytes))
		}
	}

	// 3. Outside-root path with valid schema fields is still blocked by Server.Roots confinement.
	readOutsideArgs, _ := json.Marshal(map[string]any{
		"path": outsideSecret,
	})
	resOutside := srv.callTool("read_hashlines", readOutsideArgs)
	if resOutside["isError"] != true {
		t.Fatalf("expected outside-root read_hashlines to be blocked, got %v", resOutside)
	}
	raw, _ := json.Marshal(resOutside)
	if strings.Contains(string(raw), "private outside root") {
		t.Fatalf("outside-root file contents leaked through MCP: %s", string(raw))
	}

	// 3. Every tool inputSchema must explicitly define typed object properties (no open wildcard DI).
	for _, d := range srv.toolDefs() {
		name, _ := d["name"].(string)
		schema, ok := d["inputSchema"].(map[string]any)
		if !ok || schema["type"] != "object" {
			t.Fatalf("tool %s missing strict object inputSchema: %v", name, d["inputSchema"])
		}
		props, _ := schema["properties"].(map[string]any)
		for forbidden := range map[string]bool{"roots": true, "verifier": true, "db": true, "current_user": true} {
			if _, exists := props[forbidden]; exists {
				t.Fatalf("tool %s exposes internal dependency field %q in MCP inputSchema", name, forbidden)
			}
		}
	}
}
