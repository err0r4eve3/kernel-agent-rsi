package bench

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestLoadAmdahlOpsFromChromeTraceAndAllocateBudget(t *testing.T) {
	dir := t.TempDir()
	trace := `{
  "traceEvents": [
    {"name": "gemm_kernel", "cat": "kernel", "ph": "X", "ts": 10, "dur": 300, "pid": 0, "tid": 7},
    {"name": "gemm_kernel", "cat": "kernel", "ph": "X", "ts": 320, "dur": 300, "pid": 0, "tid": 7},
    {"name": "rmsnorm_kernel", "cat": "kernel", "ph": "X", "ts": 630, "dur": 100, "pid": 0, "tid": 7},
    {"name": "rope_kernel", "cat": "kernel", "ph": "X", "ts": 740, "dur": 50, "pid": 0, "tid": 7},
    {"name": "aten::contiguous", "cat": "cpu_op", "ph": "X", "ts": 0, "dur": 20, "pid": 1, "tid": 1}
  ]
}`
	p := filepath.Join(dir, "kineto.json")
	if err := os.WriteFile(p, []byte(trace), 0o644); err != nil {
		t.Fatal(err)
	}
	ops, err := LoadAmdahlOps(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(ops) != 3 {
		t.Fatalf("expected 3 aggregated device ops, got %+v", ops)
	}
	if ops[0].Name != "gemm_kernel" || ops[0].DurationUs != 600 {
		t.Fatalf("expected gemm_kernel total 600us first, got %+v", ops[0])
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	rep, err := c.AmdahlRank(ops)
	if err != nil {
		t.Fatal(err)
	}
	plan := AllocateAmdahlBudget(rep, 40, 2)
	if plan.TopK != 2 || len(plan.Targets) != 2 {
		t.Fatalf("unexpected plan size: %+v", plan)
	}
	sum := plan.Targets[0].RecommendedSubmissions + plan.Targets[1].RecommendedSubmissions
	if sum != 40 {
		t.Fatalf("expected allocated budget sum=40, got %d (%+v)", sum, plan)
	}
	if plan.Targets[0].RecommendedSubmissions <= plan.Targets[1].RecommendedSubmissions {
		t.Fatalf("expected heavier op to receive more submissions: %+v", plan.Targets)
	}
}
