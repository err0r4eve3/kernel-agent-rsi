package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCLIFlywheelEndToEnd(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "rsi.sqlite")
	stateDir := filepath.Join(tmp, "state")
	outDir := filepath.Join(tmp, "out")
	sumPath := filepath.Join(tmp, "summary.json")

	raw := `{
		"strategy": "map-elites",
		"candidates": [
			{"id":"root","family":"baseline","verdict":"CONTROL_ONLY","speedup_pct":0,"valid":true,"case_verdicts":{"1":"CONTROL_ONLY"}},
			{"id":"it01-r0","parent_id":"root","family":"tiling-smem","verdict":"GAIN","speedup_pct":28.5,"valid":true,"case_verdicts":{"1":"GAIN"}}
		]
	}`
	if err := os.WriteFile(sumPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"flywheel", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--out-dir", outDir, "--summaries", sumPath, "--run-id", "cli-fw-1"}); err != nil {
		t.Fatalf("flywheel CLI failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "flywheel-report.json")); err != nil {
		t.Fatalf("expected flywheel-report.json: %v", err)
	}
	if err := run([]string{"audit", "--db", dbPath, "--campaign", "cli-test"}); err != nil {
		t.Fatalf("audit CLI failed: %v", err)
	}
	if err := run([]string{"active-context", "--db", dbPath, "--campaign", "cli-test", "--max-bytes", "512"}); err != nil {
		t.Fatalf("active-context CLI failed: %v", err)
	}
}
