package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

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

func TestBaselineForReusesSameRouteScoreAndRetriesCrowdedResident(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "ctrl.py")
	if err := os.WriteFile(ctrl, []byte("x=1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cntFile := filepath.Join(dir, "spawns.cnt")
	workerScript := filepath.Join(dir, "worker.py")
	// First spawn fails on second request (simulating crowded VRAM after candidate caching);
	// second spawn after Close() succeeds cleanly.
	py := `#!/usr/bin/env python3
import json, os, sys
cnt_f = ` + `"` + cntFile + `"` + `
spawns = int(open(cnt_f).read().strip()) + 1 if os.path.exists(cnt_f) else 1
open(cnt_f, "w").write(str(spawns))
reqs = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    reqs += 1
    req = json.loads(line)
    rid = req.get("id", 0)
    if spawns == 1 and reqs >= 2:
        print(json.dumps({"id": rid, "ok": False, "error": "CUDA out of memory"}))
        sys.stdout.flush()
        continue
    one = {"source_sha256": "s", "native_signature": "n", "correct": True, "compile_ok": True, "samples_us": [120.0, 120.0], "median_us": 120.0}
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): dict(one) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": one}))
    sys.stdout.flush()
`
	if err := os.WriteFile(workerScript, []byte(py), 0o755); err != nil {
		t.Fatal(err)
	}
	rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerScript}}
	defer rw.Close()

	r := &optimizeRun{
		cfg: OptimizeConfig{
			ControlPath:      ctrl,
			Cases:            []int{1, 2},
			DeviceIndices:    []int{0},
			T1Resident:       rw,
			SearchResidentT2: true,
		},
		outDir:      dir,
		sharedCache: dir,
		baselineUs:  map[int]float64{1: 95.0},
	}
	// Warm worker with 1st request so 2nd request on spawn #1 triggers simulated OOM -> Close() -> spawn #2 retry.
	if _, err := rw.MeasureMulti(adapter.MultiMeasureRequest{Ctx: context.Background(), SourcePath: ctrl, Cases: []int{1}, Samples: 2}); err != nil {
		t.Fatal(err)
	}
	got, hit := r.baselineForWithCacheHit(context.Background(), routeResident, []int{1, 2})
	if hit {
		t.Fatalf("expected cache miss on case 2")
	}
	if got[1] != 95.0 || got[2] != 120.0 {
		t.Fatalf("want case 1=95.0 (same-route score archive) and case 2=120.0 (retried fresh resident), got %v", got)
	}
}

func TestRetryInfraCapsDeterministicOOMAtSingleRetry(t *testing.T) {
	orig := infraRetryDelays
	infraRetryDelays = []time.Duration{time.Millisecond, time.Millisecond, time.Millisecond, time.Millisecond}
	defer func() { infraRetryDelays = orig }()

	oomCalls := 0
	err := retryInfra(context.Background(), func() error {
		oomCalls++
		return fmt.Errorf("%w: control failed reference on case=17: reference_oom: CUDA out of memory", adapter.ErrInfra)
	})
	if err == nil || oomCalls != 2 {
		t.Fatalf("expected OOM infra to stop after 2 attempts (1 initial + 1 retry), got calls=%d err=%v", oomCalls, err)
	}

	transientCalls := 0
	_ = retryInfra(context.Background(), func() error {
		transientCalls++
		return fmt.Errorf("%w: transient foreign GPU process", adapter.ErrInfra)
	})
	if transientCalls != 1+len(infraRetryDelays) {
		t.Fatalf("expected non-OOM infra to use full %d attempts, got %d", 1+len(infraRetryDelays), transientCalls)
	}
}
