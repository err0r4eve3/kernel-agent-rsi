package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func toolRun(cfg OptimizeConfig, dir, ext string) *optimizeRun {
	return &optimizeRun{cfg: cfg, outDir: dir, sharedCache: dir, ext: ext, ctrlRaw: []byte(lifecycleCtrl),
		defaultDev: cfg.DeviceIndices[0], baselineUs: map[int]float64{}}
}

func TestQuickEvalWithoutMultiCaseAdapter(t *testing.T) {
	cfg, tmp := lifecycleConfig(t)
	cfg.Cases = []int{1, 2}
	r := toolRun(cfg, tmp, ".c")
	eval := func(src string, cases []int) map[string]any {
		t.Helper()
		out, err := r.toolQuickEval(context.Background(), src, cases)
		if err != nil {
			t.Fatal(err)
		}
		return out.(map[string]any)
	}
	fast := strings.Replace(lifecycleCtrl, "A 40", "A 10", 1)
	res := eval(fast, nil)
	if res["passed"] != true || res["subset_only"] != false || res["verdict"] != "PASS_FASTER" {
		t.Fatalf("full evaluation: %v", res)
	}
	if sp, _ := res["objective_speedup"].(float64); sp <= 1.2 {
		t.Fatalf("objective_speedup=%v", res["objective_speedup"])
	}
	if res = eval(fast, []int{2}); res["passed"] != true || res["subset_only"] != true || res["note"] == nil {
		t.Fatalf("partial evaluation must be marked: %v", res)
	}
}

func TestQuickEvalReportExplainsEveryFailedCase(t *testing.T) {
	r := &optimizeRun{cfg: OptimizeConfig{Cases: []int{1, 2, 3}}}
	us := 50.0
	trace := "Traceback:\n" + strings.Repeat("  frame\n", 600) + "NameError: head_dim"
	res := r.quickEvalReport("", []int{1, 2, 3}, caseMeasurements{
		results: map[int]adapter.MeasureResult{1: {Correct: true, MedianUs: &us}, 2: {CheckStderr: trace}},
		missing: map[int]string{3: "adapter timed out"},
	}, map[int]float64{1: 100}, "", nil)
	errs := strings.Join(res["errors"].([]string), "\n")
	if res["passed"] != false || res["subset_only"] != false || res["all_cases"] != false || res["note"] != nil || len(res["worst_cases"].([]caseReceipt)) != 3 {
		t.Fatalf("report: %v", res)
	}
	for _, want := range []string{"cases [2]: Traceback:\n", "NameError: head_dim", "cases [3]: adapter timed out"} {
		if !strings.Contains(errs, want) {
			t.Fatalf("missing %q in %s", want, errs)
		}
	}
}

// A pruned variant that fails the re-test must not take its original down with it.
func TestDropoutNeverLosesTheUnprunedChampion(t *testing.T) {
	cfg, _ := lifecycleConfig(t)
	cfg.SkipChampionConfirm, cfg.EnableDropout, cfg.Budget = false, true, 2
	n := 0
	cfg.Proposer = &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
		if n++; n == 1 { // the "lucky" line fails every re-test; the trailing hunk is removable
			return ProposalResponse{Family: "lucky", CandidateSource: "// lucky\n#define A 10\n#define B 40\n#define C 20\nint k(){return A+B+C;}\n// noop hunk\n"}
		}
		return ProposalResponse{Family: "honest", CandidateSource: "#define A 25\n#define B 40\n#define C 20\nint k(){return A+B+C;}\n"}
	}}
	s := runLimited(t, cfg)
	if s.Best == nil || s.Best.Family != "honest" || !s.Telemetry.ChampionConfirmed {
		t.Fatalf("best=%+v confirmed=%v", s.Best, s.Telemetry.ChampionConfirmed)
	}
	if max := 2 * maxConfirmAttempts; s.Telemetry.ChampionConfirmRuns > max {
		t.Fatalf("%d re-tests, limit %d", s.Telemetry.ChampionConfirmRuns, max)
	}
	ids := map[string]int{}
	for _, c := range s.Candidates {
		if ids[c.ID]++; ids[c.ID] > 1 || strings.HasSuffix(c.ID, dropoutSuffix+dropoutSuffix) {
			t.Fatalf("candidate %s was pruned twice", c.ID)
		}
	}
}

func TestProfilerBackendRunsTheCandidateOrSaysWhyNot(t *testing.T) {
	cfg, tmp := lifecycleConfig(t)
	bin := t.TempDir()
	script := `#!/bin/sh
echo "$@" >> "` + bin + `/argv"
while [ "$1" != "-d" ]; do shift; done
printf 'Name,Calls,Total Duration (ns),Average (ns)\nmla_kernel,10,500000,50000\n' > "$2/karsi_kernel_stats.csv"
`
	if err := os.WriteFile(filepath.Join(bin, "rocprofv3"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+":/usr/bin:/bin")
	cfg.ProfilerBackend = "rocprofv3"
	r := toolRun(cfg, tmp, ".c")
	profile := func() map[string]any {
		t.Helper()
		out, err := r.toolProfileKernel(context.Background(), "x = 2\n", []int{1}, "")
		if err != nil {
			t.Fatal(err)
		}
		return out.(map[string]any)
	}
	res := profile()
	if reason, _ := res["reason"].(string); !strings.Contains(reason, "needs profile_cmd") {
		t.Fatalf("without a command: %v", res)
	}
	if _, err := os.Stat(filepath.Join(bin, "argv")); err == nil {
		t.Fatal("the profiler ran without a command to profile")
	}
	r.cfg.ProfileCmd = []string{"/bin/echo", "{source}", "{case}"}
	res = profile()
	argv, _ := os.ReadFile(filepath.Join(bin, "argv"))
	if res["backend"] != "rocprofv3" || !strings.Contains(res["profile"].(string), "mla_kernel") {
		t.Fatalf("with a command: %v\nargv: %s", res, argv)
	}
	if !strings.Contains(string(argv), "-- /bin/echo "+tmp+"/tool-drafts/draft-") {
		t.Fatalf("the profiler did not get the candidate: %s", argv)
	}
}

func TestQuickEvalFlagsRegressionAgainstNonRootParent(t *testing.T) {
	cfg, tmp := lifecycleConfig(t)
	cfg.Cases = []int{1, 2}
	r := toolRun(cfg, tmp, ".c")

	parentSrc := strings.Replace(lifecycleCtrl, "A 40", "A 10", 1)
	if out, err := r.toolQuickEval(context.Background(), parentSrc, nil); err != nil {
		t.Fatal(err)
	} else if m := out.(map[string]any); m["verdict"] != "PASS_FASTER" {
		t.Fatalf("expected parent vs root PASS_FASTER, got %v", m)
	}

	pctx := withQuickEvalParent(context.Background(), "it00", parentSrc)

	// Child is faster than root (A 25 < A 40) but slower than parent (A 25 > A 10).
	regressedChild := strings.Replace(lifecycleCtrl, "A 40", "A 25", 1)
	out, err := r.toolQuickEval(pctx, regressedChild, nil)
	if err != nil {
		t.Fatal(err)
	}
	res := out.(map[string]any)
	if res["verdict"] != "PASS_SLOWER_THAN_PARENT" || res["parent_id"] != "it00" {
		t.Fatalf("expected PASS_SLOWER_THAN_PARENT against it00, got %v", res)
	}
	if rootSp, _ := res["objective_speedup"].(float64); rootSp <= 1.0 {
		t.Fatalf("expected root speedup > 1.0, got %v", rootSp)
	}
	if parentSp, _ := res["parent_speedup"].(float64); parentSp >= 1.0 {
		t.Fatalf("expected parent_speedup < 1.0, got %v", parentSp)
	}

	// Better child beats both root and parent (A 2 < A 10 < A 40).
	fasterChild := strings.Replace(lifecycleCtrl, "A 40", "A 2", 1)
	out2, err := r.toolQuickEval(pctx, fasterChild, nil)
	if err != nil {
		t.Fatal(err)
	}
	res2 := out2.(map[string]any)
	if res2["verdict"] != "PASS_FASTER" {
		t.Fatalf("expected PASS_FASTER when beating parent, got %v", res2)
	}
	if parentSp, _ := res2["parent_speedup"].(float64); parentSp <= 1.0 {
		t.Fatalf("expected parent_speedup > 1.0, got %v", parentSp)
	}
}

func TestSingleGPUToolLoopSerializesPipelinedMode(t *testing.T) {
	r1 := &optimizeRun{cfg: OptimizeConfig{OrchestratorMode: "pipelined", PrefetchDepth: 1, Budget: 4, UseToolMicroLoop: true, DeviceIndices: []int{0}}}
	r1.initMode()
	if r1.orchMode != "sequential" {
		t.Fatalf("single-GPU tool loop must serialize pipelined mode, got %q", r1.orchMode)
	}

	rAuto := &optimizeRun{cfg: OptimizeConfig{OrchestratorMode: "auto", PrefetchDepth: 1, Budget: 4, UseToolMicroLoop: true}}
	rAuto.initMode()
	if rAuto.orchMode != "sequential" {
		t.Fatalf("single-GPU auto tool loop must pick sequential, got %q", rAuto.orchMode)
	}

	rMulti := &optimizeRun{cfg: OptimizeConfig{OrchestratorMode: "pipelined", PrefetchDepth: 1, Budget: 4, UseToolMicroLoop: true, DeviceIndices: []int{0, 1}}}
	rMulti.initMode()
	if rMulti.orchMode != "pipelined" {
		t.Fatalf("multi-GPU tool loop may stay pipelined, got %q", rMulti.orchMode)
	}

	rNonTool := &optimizeRun{cfg: OptimizeConfig{OrchestratorMode: "pipelined", PrefetchDepth: 1, Budget: 4, UseToolMicroLoop: false, DeviceIndices: []int{0}}}
	rNonTool.initMode()
	if rNonTool.orchMode != "pipelined" {
		t.Fatalf("non-tool-loop single-GPU run must keep pipelined, got %q", rNonTool.orchMode)
	}
}

func TestNoisyVerdictDoesNotPoisonBanditAndRX7900XTXArchCalibrated(t *testing.T) {
	r := negOptRun(t)
	r.bandit.ShortBudget = true
	ctrlUs, candUs := 100.0, 80.0
	for i, verd := range []string{"NOISY", "INCONCLUSIVE"} {
		c := &candidateEval{
			snap:    loopSnapshot{iter: i + 1, parentID: "p", parentSource: "parent"},
			fam:     "split-kv",
			id:      "n" + verd,
			src:     "child-" + verd,
			path:    filepath.Join(r.outDir, verd+".txt"),
			outcome: &evalOutcome{},
			rep:     funnel.ScreenReport{StageReached: "T2", Verdicts: []verify.VerdictResult{{Case: 1, Verdict: verd, ControlUs: &ctrlUs, CandidateUs: &candUs}}},
		}
		r.scoreCandidate(context.Background(), c)
		r.recordCandidate(context.Background(), c)
	}
	st := r.bandit.Stats["split-kv"]
	if st == nil || st.Attempts != 2 || st.TotalReward != 0 || st.ConsecutiveFails != 0 {
		t.Fatalf("expected neutral bandit stats (attempts=2, reward=0, fails=0), got %+v", st)
	}

	rawArch, err := os.ReadFile("../../examples/profilers/arch_rx7900xtx.json")
	if err != nil {
		t.Fatal(err)
	}
	var spec verify.ArchSpec
	if err := json.Unmarshal(rawArch, &spec); err != nil {
		t.Fatal(err)
	}
	if spec.MaxRegsPerCU == nil || *spec.MaxRegsPerCU != 98304 || spec.RegAllocGranularity == nil || *spec.RegAllocGranularity != 24 {
		t.Fatalf("unexpected arch_rx7900xtx.json spec: regs=%v gran=%v", spec.MaxRegsPerCU, spec.RegAllocGranularity)
	}

	rawProf, err := os.ReadFile("../../hardware/profiles/rx7900xtx-gfx1100.json")
	if err != nil {
		t.Fatal(err)
	}
	var prof memory.HardwareProfile
	if err := json.Unmarshal(rawProf, &prof); err != nil {
		t.Fatal(err)
	}
	if prof.ArchSpec == nil || prof.ArchSpec.MaxRegsPerCU == nil || *prof.ArchSpec.MaxRegsPerCU != 98304 || prof.ArchSpec.RegAllocGranularity == nil || *prof.ArchSpec.RegAllocGranularity != 24 {
		t.Fatalf("unexpected hardware profile arch_spec: %+v", prof.ArchSpec)
	}
	if m, ok := prof.Metrics["topology.max_regs_per_cu"]; !ok || m.Value != 98304 {
		t.Fatalf("unexpected hardware profile topology.max_regs_per_cu: %+v", m)
	}
}
