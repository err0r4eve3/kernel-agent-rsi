package adapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// A probe runs in another directory than the judge, so a relative interpreter path must not reach it.
func TestJudgePythonDoesNotDependOnTheDirectory(t *testing.T) {
	dir := t.TempDir()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for cmd, want := range map[string]string{
		"python3":                    "python3",
		"/opt/venv/bin/python":       "/opt/venv/bin/python",
		"venv/bin/python":            filepath.Join(wd, "venv/bin/python"),
		"{spec_dir}/venv/bin/python": filepath.Join(dir, "venv/bin/python"),
		"./judge.sh":                 "",
	} {
		b, err := json.Marshal(CmdAdapterSpec{CheckCmd: []string{cmd, "check"}})
		if err != nil {
			t.Fatal(err)
		}
		spec := filepath.Join(dir, "spec.json")
		if err := os.WriteFile(spec, b, 0o644); err != nil {
			t.Fatal(err)
		}
		if got := (&Runner{BridgeCmd: []string{"cli", "adapter-cmd", "--spec", spec}}).Python(); got != want {
			t.Errorf("%s: got %q, want %q", cmd, got, want)
		}
	}
}
