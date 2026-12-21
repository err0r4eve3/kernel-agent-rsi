package adapter

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestV5SandboxGuardsCandidateBeforeRefShiftAndThreads(t *testing.T) {
	dir := t.TempDir()
	specPath := filepath.Join(dir, "spec.json")
	srcPath := filepath.Join(dir, "cand.cu")
	orderLog := filepath.Join(dir, "order.log")
	offsetLog := filepath.Join(dir, "offset.log")
	if err := os.WriteFile(srcPath, []byte("// dummy kernel\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	spec := CmdAdapterSpec{
		CandidateBeforeRef:    true,
		CandidatePreflightCmd: []string{"sh", "-c", "echo cand >> '" + orderLog + "'; echo $KARSI_ALLOC_OFFSET_BYTES >> '" + offsetLog + "'"},
		ReferenceCmd:          []string{"sh", "-c", "echo ref >> '" + orderLog + "'; echo ok > '{ref_out}'"},
		CheckCmd:              []string{"sh", "-c", "echo check >> '" + orderLog + "'; test -f '{ref_out}'"},
		BenchCmd:              []string{"sh", "-c", "echo '{\"samples_us\":[10.0,10.2]}'"},
		ShiftingAllocSeed:     42,
		StructuredErrors:      true,
		TimeoutSec:            10,
	}
	raw, _ := json.Marshal(spec)
	if err := os.WriteFile(specPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	args := []string{
		"measure",
		"--spec", specPath,
		"--source", srcPath,
		"--case", "1",
		"--mode", "check",
		"--samples", "2",
		"--cache-dir", filepath.Join(dir, "cache"),
		"--monitor", "noop",
	}
	if err := RunCmdAdapterCLI(args, &out); err != nil {
		t.Fatalf("RunCmdAdapter failed: %v", err)
	}
	var mr MeasureResult
	if err := json.Unmarshal(out.Bytes(), &mr); err != nil {
		t.Fatalf("unmarshal MeasureResult: %v (%s)", err, out.String())
	}
	if !mr.Correct {
		t.Fatalf("expected Correct=true, got %+v", mr)
	}
	orderBytes, err := os.ReadFile(orderLog)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Fields(strings.TrimSpace(string(orderBytes)))
	if len(lines) < 3 || lines[0] != "cand" || lines[1] != "ref" || lines[2] != "check" {
		t.Fatalf("expected execution order [cand ref check], got %v", lines)
	}
	offBytes, err := os.ReadFile(offsetLog)
	if err != nil {
		t.Fatal(err)
	}
	offStr := strings.TrimSpace(string(offBytes))
	if offStr == "" || offStr == "0" {
		t.Fatalf("expected non-zero shifted alloc offset, got %q", offStr)
	}

	// Thread guard detects leaked thread delta via canonical probe mock.
	t.Setenv("KARSI_MOCK_PROCESS_THREADS", "12")
	_, leaked, reason := CheckThreadCountGuard(8)
	if !leaked || !strings.Contains(reason, "thread_guard") {
		t.Fatalf("expected thread leak detection, got leaked=%v reason=%q", leaked, reason)
	}
	_, leaked2, _ := CheckThreadCountGuard(12)
	if leaked2 {
		t.Fatalf("expected no leak when count unchanged")
	}
}
