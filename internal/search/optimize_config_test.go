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
