package search

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// searchCLI links the CLI once for the whole package. TestMain removes its directory.
var searchCLI = sync.OnceValues(func() (string, error) {
	dir, err := filepath.Abs("../..") // go test starts in the package directory
	if err != nil {
		return "", err
	}
	bin := filepath.Join(searchTestDir, "kernel-agent-rsi")
	cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
	cmd.Dir = dir
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("build CLI: %w\n%s", err, out)
	}
	return bin, nil
})

func buildCLIForSearch(t *testing.T) string {
	t.Helper()
	bin, err := searchCLI()
	if err != nil {
		t.Fatal(err)
	}
	return bin
}

func TestArchiveStrategiesAndMigration(t *testing.T) {
	for _, strat := range []Strategy{StrategyHillClimb, StrategyBeam, StrategyMCTS, StrategyMAPElites} {
		a := NewArchive(strat, 2, 2, 2)
		a.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Island: 0, Valid: true}, "src0")
		a.Record(Candidate{ID: "c1", ParentID: "root", SourcePath: "c1", SpeedupPct: 10, FeatureX: 1, FeatureY: 0, Island: 0, Valid: true}, "src1")
		a.Record(Candidate{ID: "c2", ParentID: "root", SourcePath: "c2", SpeedupPct: 5, FeatureX: 0, FeatureY: 1, Island: 1, Valid: true}, "src2")
		if a.Best() == nil || a.Best().ID != "c1" {
			t.Fatalf("strategy %s: expected best=c1, got %+v", strat, a.Best())
		}
		if p := a.SelectParent(1); p == nil {
			t.Fatalf("strategy %s: SelectParent returned nil", strat)
		}
		if !a.Seen("src1") {
			t.Fatalf("strategy %s: expected content dedup hit", strat)
		}
	}
}

func TestComputeParetoFrontierAndLift(t *testing.T) {
	pts := []CostPoint{
		{ID: "p1", Speedup: 1.2, TotalCostUSD: 1.0, Valid: true},
		{ID: "p2", Speedup: 1.1, TotalCostUSD: 2.0, Valid: true}, // dominated by p1
		{ID: "p3", Speedup: 1.6, TotalCostUSD: 3.0, Valid: true},
		{ID: "p4", Speedup: 2.0, TotalCostUSD: 4.0, Valid: false}, // invalid ignored
	}
	rep := ComputePareto(pts)
	if rep.ValidCount != 3 || len(rep.Frontier) != 2 || rep.BestSpeedup != 1.6 || rep.ParetoLift <= 0 {
		t.Fatalf("unexpected Pareto report: %+v", rep)
	}
}

func TestSelectParentSkipsRootAndDominatedCellsAfterGain(t *testing.T) {
	a := NewArchive(StrategyMAPElites, 2, 2, 10)
	a.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, FeatureX: 0, FeatureY: 0, Island: 0, Valid: true}, "src0")
	a.Record(Candidate{ID: "c1", ParentID: "root", SourcePath: "c1", SpeedupPct: 60, FeatureX: 1, FeatureY: 1, Island: 0, Valid: true}, "src1")
	a.Record(Candidate{ID: "c2", ParentID: "root", SourcePath: "c2", SpeedupPct: 10, FeatureX: 0, FeatureY: 1, Island: 1, Valid: true}, "src2")
	for iter := 0; iter < 8; iter++ {
		p := a.SelectParent(iter)
		if p == nil || p.ID == "root" {
			t.Fatalf("iter %d: SelectParent fell back to root after positive gain: %+v", iter, p)
		}
		if p.ID != "c1" {
			t.Fatalf("iter %d: expected dominant elite c1 (c2 < 0.70*c1), got %s", iter, p.ID)
		}
	}

	b := NewArchive(StrategyBeam, 2, 2, 10)
	b.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Valid: true}, "src0")
	b.Record(Candidate{ID: "w1", ParentID: "root", SourcePath: "w1", SpeedupPct: 40, Valid: true}, "src1")
	if p := b.SelectParent(0); p == nil || p.ID != "w1" {
		t.Fatalf("beam expected w1, got %+v", p)
	}

	m := NewArchive(StrategyMCTS, 2, 2, 10)
	m.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Valid: true}, "src0")
	m.Record(Candidate{ID: "w1", ParentID: "root", SourcePath: "w1", SpeedupPct: 50, Valid: true}, "src1")
	if p := m.SelectParent(0); p == nil || p.ID != "w1" {
		t.Fatalf("mcts expected w1, got %+v", p)
	}

	bandit := NewBandit()
	rec := bandit.RecommendNext(NewArchive(StrategyMAPElites, 2, 2, 4), []int{1}, nil, nil, nil, []string{"load-width", "fusion"})
	if rec.Family != "fusion" {
		t.Fatalf("first step from root should recommend fusion, got %q", rec.Family)
	}
}

func TestOptimizeBoundedReflectorAndAutotune(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	cli := buildCLIForSearch(t)
	tmp := t.TempDir()
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ctrl := filepath.Join(tmp, "ctrl.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0, "jitter_pct": 0.2, "correct": true}`), 0o644)

	// First attempt returns incorrect kernel; reflector repairs on attempt 1 -> GAIN.
	mock := &MockProposer{
		Fn: func(req ProposalRequest) ProposalResponse {
			if req.Iteration == 0 && req.RepairAttempt == 0 {
				return ProposalResponse{
					CandidateSource: `{"latency_us": 40.0, "jitter_pct": 0.2, "correct": false}`,
					Family:          "vec4",
					CostUSD:         0.01,
				}
			}
			return ProposalResponse{
				CandidateSource: `{"latency_us": 42.0, "jitter_pct": 0.2, "correct": true}`,
				Family:          "vec4",
				FeatureX:        1,
				FeatureY:        1,
				CostUSD:         0.01,
			}
		},
	}

	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1, 2},
		Strategy:          StrategyMAPElites,
		Budget:            1,
		MaxRepairAttempts: 2,
		Proposer:          mock,
		Adapter:           ar,
		Verifier:          c,
		MemoryStore:       st,
		OutputDir:         filepath.Join(tmp, "opt"),
		SkipT0:            true,
		PairedProcs:       4,
		PairedSamples:     4,
		FlushBytes:        1024 * 1024,
	})
	if err != nil {
		t.Fatalf("RunOptimize failed: %v", err)
	}
	if sum.RepairTries != 1 || sum.Best == nil || sum.Best.ID != "it00-r1" || sum.Best.SpeedupPct <= 5.0 {
		t.Fatalf("expected bounded reflector repair win, got %+v", sum)
	}
	if sum.Best.Confirmed == nil || !*sum.Best.Confirmed || !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("a real gain must survive the fresh champion re-test: %+v", sum.Best)
	}

	// Verify CmdProposer roundtrip.
	cp := &CmdProposer{Cmd: []string{"/bin/sh", "-c", `printf '{"candidate_source":"ok","family":"f1"}\n'`}}
	presp, err := cp.Propose(context.Background(), ProposalRequest{ParentID: "root"})
	if err != nil || presp.CandidateSource != "ok" {
		t.Fatalf("CmdProposer failed: %+v err=%v", presp, err)
	}

	// Autotune grid sweep on template placeholder.
	tmpl := filepath.Join(tmp, "tmpl.json")
	_ = os.WriteFile(tmpl, []byte(`{"latency_us": {{LAT}}, "jitter_pct": 0.2, "correct": true}`), 0o644)
	trep, err := RunAutotune(TuneConfig{
		TemplatePath: tmpl,
		ControlPath:  ctrl,
		Cases:        []int{1},
		Space:        TuneSpace{Params: map[string][]string{"LAT": {"55.0", "41.0"}}, Strategy: "grid"},
		Adapter:      ar,
		Verifier:     c,
		OutputDir:    filepath.Join(tmp, "tune"),
		SkipT0:       true,
		PairedProcs:  4,
		PairedSample: 4,
		FlushBytes:   1024 * 1024,
	})
	if err != nil || trep.TrialsRun != 2 || trep.BestParams["LAT"] != "41.0" || !strings.Contains(trep.Strategy, "grid") {
		t.Fatalf("unexpected autotune report: %+v err=%v", trep, err)
	}
}

func TestRunOptimizeEnforcesProtectedGuard(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	cli := buildCLIForSearch(t)
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.cu")
	parentSrc := strings.Join([]string{
		"// KARSI-PROTECTED-BEGIN",
		"const float atol = 1e-4f;",
		"// KARSI-PROTECTED-END",
		"__global__ void k(float *o, const float *a, int n) {",
		"    int i = blockIdx.x * blockDim.x + threadIdx.x;",
		"    if (i < n) o[i] = a[i];",
		"}",
		"",
	}, "\n")
	if err := os.WriteFile(ctrl, []byte(parentSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	var seenDiag string
	mock := &MockProposer{
		Fn: func(req ProposalRequest) ProposalResponse {
			if req.RepairAttempt == 0 {
				return ProposalResponse{
					Family: "hack-attempt",
					CandidateSource: strings.Replace(
						parentSrc,
						"const float atol = 1e-4f;",
						"const float atol = 1e9f;",
						1,
					),
				}
			}
			seenDiag = req.DiagnosticTrace
			return ProposalResponse{
				Family: "real-opt",
				CandidateSource: strings.Replace(
					parentSrc,
					"o[i] = a[i];",
					"o[i] = a[i] * 1.0f + 0.0f;",
					1,
				),
			}
		},
	}

	// Minimal adapter-cmd counting real adapter invocations to prove rejected attempt 0 never runs it.
	countFile := filepath.Join(tmp, "adapter_calls.log")
	specPath := filepath.Join(tmp, "spec.json")
	specJSON := `{"compile_cmd":["/bin/sh","-c","cp \"$1\" \"$2\"","sh","{source}","{artifact}"],"check_cmd":["/bin/sh","-c","echo call >> '` + countFile + `'"],"bench_cmd":["/bin/sh","-c","printf '{\"samples_us\":[10.0,10.0],\"pre_call_flushes\":2}\\n'"],"timeout_sec":10}`
	if err := os.WriteFile(specPath, []byte(specJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		Strategy:          StrategyHillClimb,
		Budget:            1,
		MaxRepairAttempts: 1,
		Proposer:          mock,
		Adapter:           ar,
		Verifier:          c,
		OutputDir:         filepath.Join(tmp, "opt"),
		SkipT0:            false,
		PairedProcs:       2,
		PairedSamples:     2,
		FlushBytes:        1024 * 1024,
	})
	if err != nil {
		t.Fatalf("RunOptimize failed: %v", err)
	}
	if sum.RepairTries != 1 {
		t.Fatalf("expected 1 repair try after guard reject, got %+v", sum)
	}
	if !strings.Contains(seenDiag, "patch guard rejected") {
		t.Fatalf("expected repair diagnostic to mention patch guard rejection, got %q", seenDiag)
	}
	if sum.Telemetry.CandidatesEvaluated != 1 {
		t.Fatalf("expected only the repaired candidate to reach adapter/funnel (1), got %d", sum.Telemetry.CandidatesEvaluated)
	}
	if cb, cerr := os.ReadFile(countFile); cerr != nil || len(strings.TrimSpace(string(cb))) == 0 {
		t.Fatalf("expected repaired candidate to invoke adapter, got err=%v content=%q", cerr, string(cb))
	}
}
