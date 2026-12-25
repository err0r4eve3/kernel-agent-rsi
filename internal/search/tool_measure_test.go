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
