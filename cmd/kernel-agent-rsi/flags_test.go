package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestExpandProfileCmdVars(t *testing.T) {
	in := []string{"python3", "{spec_dir}/fi_harness.py", "profile", "--cfg", "{config_dir}/cfg.json", "--src", "{source}", "--case", "{case}"}
	got := expandProfileCmdVars(in, "/opt/spec", "/opt/cfg")
	want := []string{"python3", "/opt/spec/fi_harness.py", "profile", "--cfg", "/opt/cfg/cfg.json", "--src", "{source}", "--case", "{case}"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestUpsertMCPServersJSONPreservesKeysAndSymlink(t *testing.T) {
	dir := t.TempDir()
	dotfile := filepath.Join(dir, "dotfile.json")
	initial := `{"theme":"dark","mcpServers":{"other":{"command":"other-mcp"}}}`
	if err := os.WriteFile(dotfile, []byte(initial), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "settings.json")
	if err := os.Symlink(dotfile, link); err != nil {
		t.Fatal(err)
	}

	entry := map[string]any{
		"command": "/opt/karsi/bin/kernel-agent-rsi",
		"args":    []string{"mcp", "--adapter-spec", "/opt/spec.json"},
	}
	if _, err := upsertMCPServersJSON(link, "kernel-agent-rsi", entry); err != nil {
		t.Fatalf("upsert: %v", err)
	}

	fi, err := os.Lstat(link)
	if err != nil || fi.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("expected symlink to be preserved, got mode=%v err=%v", fi.Mode(), err)
	}
	if _, err := os.Stat(link + ".bak.karsi"); err != nil {
		t.Fatalf("expected backup file: %v", err)
	}
	if info, err := os.Stat(dotfile); err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("the file of the user has a new mode: %v, %v", info, err)
	}
	raw, err := os.ReadFile(dotfile)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if doc["theme"] != "dark" {
		t.Fatalf("lost top-level key: %v", doc)
	}
	servers := doc["mcpServers"].(map[string]any)
	if _, ok := servers["other"]; !ok {
		t.Fatalf("lost existing MCP server: %v", servers)
	}
	if _, ok := servers["kernel-agent-rsi"]; !ok {
		t.Fatalf("missing upserted server: %v", servers)
	}
}

func TestCmdBenchSWEKernelImportCLI(t *testing.T) {
	root := t.TempDir()
	eDir := filepath.Join(root, "sgl-project_sglang", "24728", "e0")
	if err := os.MkdirAll(eDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(eDir, "metadata.yaml"), []byte("repo: sgl-project/sglang\nsource_type: pytorch\ntarget_type: triton\narchitecture: sm70+\ndescription: >\n  DeepSeek-V4 fused hash topk\n"), 0o644)
	_ = os.WriteFile(filepath.Join(eDir, "infra.py"), []byte("FULL_WORKLOADS = [Workload(\"w1\")]\ndef generate_inputs(w, device=\"cuda\"): return {}\n"), 0o644)
	_ = os.WriteFile(filepath.Join(eDir, "source.py"), []byte("def source_impl(**kw): return None\n"), 0o644)
	_ = os.WriteFile(filepath.Join(eDir, "target.py"), []byte("def optimized_impl(**kw): return None\n"), 0o644)
	outDir := filepath.Join(t.TempDir(), "skb-out")
	if err := cmdBench([]string{"swe-kernel-import", "--file", root, "--arch", "gfx1100", "--query", "fused hash topk", "--out-dir", outDir}); err != nil {
		t.Fatalf("cmdBench swe-kernel-import: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "skb_karsi_adapter.py")); err != nil {
		t.Fatalf("expected exported shared adapter: %v", err)
	}
}
