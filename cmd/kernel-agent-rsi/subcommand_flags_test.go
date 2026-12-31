package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSubcommandsRefuseFlagsTheyDoNotRead(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for _, args := range [][]string{
		{"memory", "verify", "--query", "x"},
		{"memory", "recall", "--rebuild"},
		{"bench", "roofline", "--baseline-file", "x"},
	} {
		c := (&campaignFixture{t: t, dir: dir, bin: testCLIBin(t)}).command(args...)
		if out, err := c.CombinedOutput(); err == nil || !strings.Contains(string(out), "not defined") {
			t.Errorf("%v: %v %s", args, err, out)
		}
	}
}

func TestMemoryVerifyChangesNothing(t *testing.T) {
	t.Parallel()
	f := &campaignFixture{t: t, dir: t.TempDir(), bin: testCLIBin(t)}
	f.verify, _ = filepath.Abs("../../target/release/karsi-verify")
	root := filepath.Join(f.dir, "mem")
	if out, err := f.command("memory", "append", "--root", root, "--id", "e1", "--family", "tiling", "--verdict", "GAIN", "--summary", "s").CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	snapshot := func() string {
		var b strings.Builder
		_ = filepath.WalkDir(root, func(p string, d os.DirEntry, _ error) error {
			if fi, err := d.Info(); err == nil && !d.IsDir() {
				b.WriteString(p + " " + fi.ModTime().String() + "\n")
			}
			return nil
		})
		return b.String()
	}
	before := snapshot()
	if out, err := f.command("memory", "verify", "--root", root).CombinedOutput(); err != nil {
		t.Fatalf("%v %s", err, out)
	}
	if after := snapshot(); after != before {
		t.Errorf("verify wrote files:\nbefore\n%s\nafter\n%s", before, after)
	}
}

func TestBenchAmdahlBaselineCompareSubprocessCLI(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	f := &campaignFixture{t: t, dir: dir, bin: testCLIBin(t)}
	f.verify, _ = filepath.Abs("../../target/release/karsi-verify")

	baseFile := filepath.Join(dir, "base_2pass.json")
	candFile := filepath.Join(dir, "cand_4pass.json")
	if err := os.WriteFile(baseFile, []byte(`[{"name":"dequant_mxfp4","duration_us":600},{"name":"grouped_moe_small","duration_us":80}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candFile, []byte(`[{"name":"dequant_mxfp4","duration_us":80},{"name":"grouped_moe_small","duration_us":360}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := f.command("bench", "amdahl", "--file", candFile, "--baseline-file", baseFile, "--passes", "4", "--baseline-passes", "2", "--total-budget", "10", "--top-k", "2").CombinedOutput()
	if err != nil {
		t.Fatalf("bench amdahl --baseline-file failed: %v\n%s", err, string(out))
	}
	var doc struct {
		BaselinePasses     int     `json:"baseline_passes"`
		CandidatePasses    int     `json:"candidate_passes"`
		BaselinePerPassUs  float64 `json:"baseline_per_pass_us"`
		CandidatePerPassUs float64 `json:"candidate_per_pass_us"`
		PerPassSpeedup     float64 `json:"per_pass_speedup"`
		RegressedOps       []struct {
			Name    string  `json:"name"`
			DeltaUs float64 `json:"delta_us"`
		} `json:"regressed_ops"`
	}
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("invalid bench amdahl JSON: %v\n%s", err, string(out))
	}
	if doc.BaselinePasses != 2 || doc.CandidatePasses != 4 || doc.BaselinePerPassUs != 340 || doc.CandidatePerPassUs != 110 {
		t.Fatalf("unexpected normalized per-pass summary: %+v", doc)
	}
	if len(doc.RegressedOps) != 1 || doc.RegressedOps[0].Name != "grouped_moe_small" || doc.RegressedOps[0].DeltaUs != 50 {
		t.Fatalf("expected grouped_moe_small (+50us/pass) in regressed_ops, got %+v", doc.RegressedOps)
	}
}

// A remote job runs in its own directory, so it gets its inputs and gives its results back only through these flags.
func TestQueueJobCarriesItsFiles(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	f := &campaignFixture{t: t, dir: dir, bin: testCLIBin(t)}
	in := filepath.Join(dir, "local.txt")
	if err := os.WriteFile(in, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	q := filepath.Join(dir, "q")
	for _, args := range [][]string{
		{"queue", "enqueue", "--dir", q, "--id", "j1", "--cmd-json", `["cp","in.txt","out.txt"]`, "--file", "in.txt=" + in, "--output", "out.txt"},
		{"queue", "drain", "--dir", q},
		{"queue", "collect", "--attempt-dir", filepath.Join(q, "attempts", "j1"), "--dest-dir", filepath.Join(dir, "got")},
	} {
		if out, err := f.command(args...).CombinedOutput(); err != nil {
			t.Fatalf("%v: %v %s", args, err, out)
		}
	}
	if b, err := os.ReadFile(filepath.Join(dir, "got", "out.txt")); err != nil || string(b) != "hello" {
		t.Fatalf("collected %q, %v", b, err)
	}
}
