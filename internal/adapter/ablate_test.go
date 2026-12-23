package adapter

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// An ablated kernel is wrong on purpose. Its timing must come back, its check must not run, and nothing it
// leaves behind may make a later normal measurement of the same source pass.
func TestAblationTimesWithoutJudging(t *testing.T) {
	dir := t.TempDir()
	src, spec := filepath.Join(dir, "k.cu"), filepath.Join(dir, "spec.json")
	b, err := json.Marshal(CmdAdapterSpec{
		CompileCmd:       []string{"cp", "{source}", "{artifact}"},
		CheckCmd:         []string{"/bin/sh", "-c", "echo wrong output >&2; exit 1"},
		CheckMultiCmd:    []string{"/bin/sh", "-c", "echo wrong output >&2; exit 1"},
		BenchCmd:         []string{"echo", "[10.0, 12.0]"},
		BenchMultiCmd:    []string{"echo", `{"cases":{"1":{"samples_us":[10.0, 12.0]}}}`},
		StructuredErrors: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	for path, text := range map[string][]byte{src: []byte("kernel"), spec: b} {
		if err := os.WriteFile(path, text, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	run := func(multi, ablate bool) MeasureResult {
		t.Helper()
		args := []string{"--spec", spec, "measure", "--source", src, "--case", "1"}
		if multi {
			args = []string{"--spec", spec, "measure-multi", "--source", src, "--cases", "1"}
		}
		args = append(args, "--timing-mode", "warm", "--cache-dir", filepath.Join(dir, "cache", "c"))
		if ablate {
			args = append(args, "--ablate")
		}
		var out bytes.Buffer
		if err := RunCmdAdapterCLI(args, &out); err != nil {
			t.Fatalf("multi=%v ablate=%v: %v", multi, ablate, err)
		}
		if !multi {
			var res MeasureResult
			if err := json.Unmarshal(out.Bytes(), &res); err != nil {
				t.Fatal(err)
			}
			return res
		}
		var env struct {
			Results map[string]MeasureResult `json:"results"`
		}
		if err := json.Unmarshal(out.Bytes(), &env); err != nil {
			t.Fatal(err)
		}
		return env.Results["1"]
	}
	for _, multi := range []bool{false, true} {
		if got := run(multi, true); got.Correct || got.ErrorStage != AblationStage || got.MedianUs == nil {
			t.Fatalf("multi=%v ablation: %+v", multi, got)
		}
		if got := run(multi, false); got.Correct || got.ErrorStage != "check" {
			t.Fatalf("multi=%v normal run after an ablation: %+v", multi, got)
		}
	}
}
