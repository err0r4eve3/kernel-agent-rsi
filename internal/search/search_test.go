package search

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
)

// searchCLI links the CLI once for the whole package. TestMain removes its directory.
var searchCLI = sync.OnceValues(func() (string, error) {
	dir, err := filepath.Abs("../..")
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
		{ID: "p2", Speedup: 1.1, TotalCostUSD: 2.0, Valid: true},
		{ID: "p3", Speedup: 1.6, TotalCostUSD: 3.0, Valid: true},
		{ID: "p4", Speedup: 2.0, TotalCostUSD: 4.0, Valid: false},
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
