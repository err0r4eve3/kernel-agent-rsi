package search

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOptimizeConfigRefusesUnknownKeys(t *testing.T) {
	load := func(body string) error {
		p := filepath.Join(t.TempDir(), "c.json")
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		_, _, err := LoadOptimizeConfigFile(p)
		return err
	}
	if err := load(`{"cases":[1],"paired_proc":4}`); err == nil || !strings.Contains(err.Error(), "paired_proc") {
		t.Errorf("a misspelled key has no effect and no error: %v", err)
	}
	if err := load(`{"$schema":"x","_comment":"y","cases":[1]}`); err != nil {
		t.Errorf("comments are refused: %v", err)
	}
	examples, err := filepath.Glob("../../examples/*/optimize-config*.json")
	if err != nil || len(examples) == 0 {
		t.Fatalf("no example configs: %v", err)
	}
	for _, p := range examples {
		if _, _, err := LoadOptimizeConfigFile(p); err != nil {
			t.Errorf("%s: %v", p, err)
		}
	}
}

// The paths of a config start at its own folder, so that each command that reads it finds the same files.
func TestConfigPathsStartAtTheConfig(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "optimize-config.json")
	if err := os.WriteFile(p, []byte(`{"control_path":"base.py","memory_root":"mem","verifier_rules_dir":"none","hardware_dir":"/abs/hw"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, _, err := LoadOptimizeConfigFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ControlPath != filepath.Join(dir, "base.py") || cfg.MemoryRoot != filepath.Join(dir, "mem") || cfg.VerifierRulesDir != "none" || cfg.HardwareDir != "/abs/hw" {
		t.Fatalf("control=%q memory=%q rules=%q hardware=%q", cfg.ControlPath, cfg.MemoryRoot, cfg.VerifierRulesDir, cfg.HardwareDir)
	}
}
