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

	// Verify per-pass normalization (4 passes vs 2 passes) and operator regression detection.
	baseTrace := `[
  {"name":"dequant_mxfp4","duration_us":600},
  {"name":"grouped_moe_small","duration_us":80},
  {"name":"gdn_recurrence","duration_us":400}
]` // 2 passes -> per-pass: dequant=300, moe_small=40, gdn=200 (total=540 us/pass)
	candTrace := `[
  {"name":"dequant_mxfp4","duration_us":80},
  {"name":"grouped_moe_small","duration_us":360},
  {"name":"gdn_recurrence","duration_us":400}
]` // 4 passes -> per-pass: dequant=20, moe_small=90 (REGRESSED +50us!), gdn=100 (total=210 us/pass)
	baseFile := filepath.Join(dir, "base_2pass.json")
	candFile := filepath.Join(dir, "cand_4pass.json")
	if err := os.WriteFile(baseFile, []byte(baseTrace), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candFile, []byte(candTrace), 0o644); err != nil {
		t.Fatal(err)
	}
	bOps, err := LoadAmdahlOps(baseFile)
	if err != nil {
		t.Fatal(err)
	}
	cOps, err := LoadAmdahlOps(candFile)
	if err != nil {
		t.Fatal(err)
	}
	bRep, err := c.AmdahlRank(NormalizeAmdahlOpsPerPass(bOps, 2))
	if err != nil {
		t.Fatal(err)
	}
	cRep, err := c.AmdahlRank(NormalizeAmdahlOpsPerPass(cOps, 4))
	if err != nil {
		t.Fatal(err)
	}
	cmp := CompareAmdahlRanks(bRep, cRep, 2, 4)
	if cmp.BaselinePerPassUs != 540 || cmp.CandidatePerPassUs != 210 {
		t.Fatalf("unexpected per-pass totals: base=%.1f cand=%.1f", cmp.BaselinePerPassUs, cmp.CandidatePerPassUs)
	}
	if len(cmp.RegressedOps) != 1 || cmp.RegressedOps[0].Name != "grouped_moe_small" || cmp.RegressedOps[0].DeltaUs != 50 {
		t.Fatalf("expected grouped_moe_small (+50us/pass) flagged in RegressedOps, got %+v", cmp.RegressedOps)
	}
}

func TestLoadAmdahlOpsFiltersNonPatchableAndMapsSources(t *testing.T) {
	dir := t.TempDir()
	hipPath := filepath.Join(dir, "dsa.hip")
	hipSrc := "namespace flash {\n__global__ void dsa_kernel(float* x) {\n    x[0] = 1.0f;\n}\n}\n"
	if err := os.WriteFile(hipPath, []byte(hipSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	pyPath := filepath.Join(dir, "norm_gluon.py")
	pySrc := "import triton\n\n@gluon.jit\ndef gluon_norm(X):\n    pass\n"
	if err := os.WriteFile(pyPath, []byte(pySrc), 0o644); err != nil {
		t.Fatal(err)
	}

	trace := `{
  "traceEvents": [
    {"name": "Cijk_Alik_Bljk_BBS_MT128x128x64_SE", "cat": "kernel", "ph": "X", "ts": 10, "dur": 550, "pid": 0, "tid": 7},
    {"name": "triton_poi_fused_add_0", "cat": "kernel", "ph": "X", "ts": 570, "dur": 150, "pid": 0, "tid": 7, "args": {"kernel_file": "/tmp/torchinductor_u/ab/cd.py"}},
    {"name": "_ZN5flash10dsa_kernelEPf.kd", "cat": "kernel", "ph": "X", "ts": 730, "dur": 200, "pid": 0, "tid": 7},
    {"name": "gluon_norm_0d1d2", "cat": "kernel", "ph": "X", "ts": 940, "dur": 100, "pid": 0, "tid": 7, "args": {"kernel_file": "` + pyPath + `(4): gluon_norm"}}
  ]
}`
	tracePath := filepath.Join(dir, "mixed.json")
	if err := os.WriteFile(tracePath, []byte(trace), 0o644); err != nil {
		t.Fatal(err)
	}
	ops, err := LoadAmdahlOps(tracePath)
	if err != nil {
		t.Fatal(err)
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
	if rep.NonPatchableSharePct != 70.0 || rep.PatchableSharePct != 30.0 {
		t.Fatalf("unexpected share split: patchable=%.2f non_patchable=%.2f (%+v)", rep.PatchableSharePct, rep.NonPatchableSharePct, rep)
	}
	for _, item := range rep.Ranked {
		if !item.Patchable && item.CappedCeiling != 1.0 {
			t.Fatalf("expected non-patchable op locked at 1.0x, got %+v", item)
		}
	}
	plan := AllocateAmdahlBudget(rep, 40, 5)
	if plan.TopK != 2 || len(plan.Targets) != 2 {
		t.Fatalf("expected only 2 patchable targets, got %+v", plan)
	}
	if plan.Targets[0].RecommendedSubmissions+plan.Targets[1].RecommendedSubmissions != 40 {
		t.Fatalf("expected all 40 submissions allocated to patchable targets: %+v", plan)
	}
	if plan.Targets[0].SourceFile != hipPath || plan.Targets[0].SourceLine == nil || *plan.Targets[0].SourceLine != 2 {
		t.Fatalf("expected dsa.hip:2 for top target, got %+v", plan.Targets[0])
	}
	if plan.Targets[1].SourceFile != pyPath || plan.Targets[1].SourceLine == nil || *plan.Targets[1].SourceLine != 3 {
		t.Fatalf("expected norm_gluon.py:3 for second target, got %+v", plan.Targets[1])
	}
}

// TestAmdahlBudgetFollowsTheTimeThatCanGoAway: the longer operator can only become 1.05x faster, so it gets less.
func TestAmdahlBudgetFollowsTheTimeThatCanGoAway(t *testing.T) {
	t.Parallel()
	plan := AllocateAmdahlBudget(verify.AmdahlRankReport{Ranked: []verify.AmdahlOpRanked{
		{Name: "near_its_floor", SharePct: 50, SpeedupCapUsed: 1.05, CappedCeiling: 1.02, Patchable: true},
		{Name: "slow_kernel", SharePct: 30, SpeedupCapUsed: 10, CappedCeiling: 1.37, Patchable: true},
	}}, 40, 2)
	got := map[string]int{}
	for _, target := range plan.Targets {
		got[target.Name] = target.RecommendedSubmissions
	}
	// 50 * (1 - 1/1.05) = 2.4 and 30 * (1 - 1/10) = 27 percent of the step can go away.
	if got["slow_kernel"] != 35 || got["near_its_floor"] != 5 {
		t.Errorf("budget %v, want 35 for slow_kernel and 5 for near_its_floor", got)
	}
}
