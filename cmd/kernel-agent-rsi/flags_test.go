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
	if err := os.WriteFile(dotfile, []byte(initial), 0o644); err != nil {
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
