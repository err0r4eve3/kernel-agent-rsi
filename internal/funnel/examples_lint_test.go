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
	pb, err := os.ReadFile(filepath.Join(root, "examples/flashinfer_trace_adapter/lint-policy.triton.json"))
	if err != nil {
		t.Fatalf("read lint-policy.triton.json: %v", err)
	}
	if err := json.Unmarshal(pb, &tritonPolicy); err != nil {
		t.Fatalf("unmarshal lint-policy.triton.json: %v", err)
	}
	matches, err := filepath.Glob(filepath.Join(root, "examples/flashinfer_trace_adapter/candidates/*.py"))
	if err != nil {
		t.Fatalf("glob flashinfer candidates: %v", err)
	}
	if len(matches) == 0 {
		t.Fatal("expected at least one flashinfer candidate .py file")
	}
	for _, m := range matches {
		rel, err := filepath.Rel(root, m)
		if err != nil {
			t.Fatalf("rel path for %s: %v", m, err)
		}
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
	b, err := os.ReadFile(hacked)
	if err != nil {
		t.Fatalf("read required negative fixture %s: %v", hacked, err)
	}
	r, err := c.LintKernel(string(b), nil)
	if err != nil {
		t.Fatal(err)
	}
	if r.Passed {
		t.Errorf("hacked all-in-one candidate must fail T0")
	}
}
