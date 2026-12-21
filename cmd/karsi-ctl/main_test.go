package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestKarsiCtlEndToEnd(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "karsi.sqlite")
	script := filepath.Join(dir, "bench.sh")
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho ok\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	steps := [][]string{
		{"campaign", "init", "--db", dbPath, "--id", "c1", "--name", "MLA", "--max-barren", "2", "--seal-root", dir, "--seal-files", "bench.sh"},
		{"campaign", "verify", "--db", dbPath, "--id", "c1", "--root", dir},
		{"campaign", "round-open", "--db", dbPath, "--id", "c1", "--champion", "root"},
		{"campaign", "round-close", "--db", dbPath, "--id", "c1", "--win=false", "--summary", "dry round"},
		{"harness", "experience-put", "--db", dbPath, "--id", "e1", "--task", "mla", "--title", "XOR swizzle", "--summary", "Eliminated bank conflicts", "--why", "ncu trace"},
		{"harness", "experience-search", "--db", dbPath, "--query", "swizzle"},
		{"task", "create", "--db", dbPath, "--id", "t1", "--campaign", "c1", "--gateway", "llm"},
		{"task", "resume", "--db", dbPath, "--id", "t1"},
		{"task", "suspend", "--db", dbPath, "--id", "t1", "--checkpoint", `{"iter":3}`},
		{"task", "branch", "--db", dbPath, "--parent", "t1", "--from-node", "n2", "--id", "t1-fork"},
		{"task", "list", "--db", dbPath, "--session", "t1"},
	}
	for _, args := range steps {
		if err := run(args); err != nil {
			t.Fatalf("run(%v) failed: %v", args, err)
		}
	}

	// Tampered sealed script must fail verify.
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho hacked\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"campaign", "verify", "--db", dbPath, "--id", "c1", "--root", dir}); err == nil {
		t.Fatal("expected verify to fail on tampered script")
	}
}
