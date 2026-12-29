package search

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"
)

// searchCLI links the CLI once for the whole package. TestMain removes its directory.
var searchCLI = sync.OnceValues(func() (string, error) {
	if envBin := os.Getenv("KARSI_TEST_CLI_BIN"); envBin != "" {
		if info, err := os.Stat(envBin); err == nil && !info.IsDir() {
			return envBin, nil
		}
	}
	dir, err := filepath.Abs("../..")
	if err != nil {
		return "", err
	}
	bin := filepath.Join(searchTestDir, "kernel-agent-rsi")
	cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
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
		if strat == StrategyMAPElites {
			// Record() with MigrationInterval=2 auto-migrated island 0 elite c1 into island 1 cell "1:0".
			if got := a.islands[1]["1:0"]; got == nil || got.ID != "c1" {
				t.Fatalf("expected auto-migration to copy island 0 elite c1 into island 1 cell 1:0, got %+v", got)
			}
			// Also verify explicit Migrate() moves elites when auto-migration has not fired yet.
			b := NewArchive(StrategyMAPElites, 2, 2, 10)
			b.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Island: 0, Valid: true}, "src0")
			b.Record(Candidate{ID: "c1", ParentID: "root", SourcePath: "c1", SpeedupPct: 10, FeatureX: 1, FeatureY: 0, Island: 0, Valid: true}, "src1")
			b.Record(Candidate{ID: "c2", ParentID: "root", SourcePath: "c2", SpeedupPct: 5, FeatureX: 0, FeatureY: 1, Island: 1, Valid: true}, "src2")
			if b.islands[1]["1:0"] != nil {
				t.Fatalf("precondition failed: c1 already in island 1 before Migrate()")
			}
			if m := b.Migrate(); m == 0 {
				t.Fatalf("MAP-Elites Migrate() moved 0 candidates across 2 populated islands")
			}
			if got := b.islands[1]["1:0"]; got == nil || got.ID != "c1" {
				t.Fatalf("expected island 0 elite c1 to migrate into island 1 cell 1:0, got %+v", got)
			}
		}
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
