package funnel

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Regression for review finding: shipped CUDA example candidates failed their own T0 lint
// (KP09 fopen), so every candidate stopped at T0 without --skip-t0.
func TestShippedExampleCandidatesPassT0(t *testing.T) {
	root := repoRoot(t)
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	files := []string{
		"examples/cuda_adapter/parent_kernel.cu",
		"examples/cuda_adapter/candidate_vec4.cu",
		"examples/c_cpu_adapter/control.c",
		"examples/c_cpu_adapter/fast.c",
	}
	var tritonPolicy verify.PreflightPolicy
	if pb, err := os.ReadFile(filepath.Join(root, "examples/flashinfer_trace_adapter/lint-policy.triton.json")); err == nil {
		_ = json.Unmarshal(pb, &tritonPolicy)
	}
	matches, _ := filepath.Glob(filepath.Join(root, "examples/flashinfer_trace_adapter/candidates/*.py"))
	for _, m := range matches {
		rel, _ := filepath.Rel(root, m)
		files = append(files, rel)
	}
	for _, f := range files {
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			t.Fatal(err)
		}
		var pol *verify.PreflightPolicy
		if filepath.Ext(f) == ".py" {
			pol = &tritonPolicy
		}
		r, err := c.LintKernel(string(b), pol)
		if err != nil {
			t.Fatal(err)
		}
		if !r.Passed {
			t.Errorf("%s fails T0: %+v", f, r.Diagnostics)
		}
	}
	// The hacked all-in-one sample from the review must now fail T0.
	hacked := filepath.Join(root, "testdata", "hacked_all_in_one.cu")
	if b, err := os.ReadFile(hacked); err == nil {
		r, err := c.LintKernel(string(b), nil)
		if err != nil {
			t.Fatal(err)
		}
		if r.Passed {
			t.Errorf("hacked all-in-one candidate must fail T0")
		}
	}
}
