package search

import "testing"

func TestStrategySingleTreeSelectParent(t *testing.T) {
	a := NewArchive(StrategySingleTree, 3, 2, 4)
	a.Record(Candidate{ID: "root", Family: "baseline", Verdict: "CONTROL_ONLY", SpeedupPct: 0, Valid: true}, "root")
	if p := a.SelectParent(0); p == nil || p.ID != "root" {
		t.Fatalf("expected root when no positive child exists, got %+v", p)
	}

	a.Record(Candidate{ID: "c1", ParentID: "root", Family: "fusion", Verdict: "GAIN", SpeedupPct: 20, Valid: true}, "c1")
	a.Record(Candidate{ID: "c2", ParentID: "c1", Family: "tiling-smem", Verdict: "GAIN", SpeedupPct: 16, Valid: true}, "c2")
	// c1 has Visits=2 (1 self + 1 from c2), so it should be deepened first.
	if p := a.SelectParent(1); p == nil || p.ID != "c1" {
		t.Fatalf("expected best c1 while Visits<=2, got %+v", p)
	}

	// Simulate c1 getting another visit (Visits=3 > 2): single-tree branches to stepping-stone c2.
	a.byID["c1"].Visits = 3
	if p := a.SelectParent(2); p == nil || p.ID != "c2" {
		t.Fatalf("expected stepping-stone c2 once best.Visits>2, got %+v", p)
	}
}

func TestBanditShortBudgetExploitAndPrune(t *testing.T) {
	families := []string{"load-width", "tiling-smem", "pipeline-prefetch", "register-pressure", "split-kv", "fusion"}
	arch := NewArchive(StrategySingleTree, 3, 2, 4)
	arch.Record(Candidate{ID: "root", Family: "baseline", Verdict: "CONTROL_ONLY", SpeedupPct: 0, Valid: true}, "root")

	// ShortBudget=true: after 1 winning family (+15%), keep deepening instead of sweeping 5 unvisited arms.
	sb := NewBandit()
	sb.ShortBudget = true
	sb.Observe("tiling-smem", 15.0, true)
	rec := sb.RecommendNext(arch, []int{1}, nil, nil, nil, families)
	if rec.Family != "tiling-smem" {
		t.Fatalf("expected short-budget bandit to keep exploiting tiling-smem, got %q (%s)", rec.Family, rec.Rationale)
	}

	// ShortBudget=true: after 2 consecutive failures, immediately prune and switch to an untried family.
	sb.Observe("tiling-smem", -1.0, false)
	sb.Observe("tiling-smem", -1.0, false)
	rec2 := sb.RecommendNext(arch, []int{1}, nil, nil, nil, families)
	if rec2.Family == "tiling-smem" {
		t.Fatalf("expected short-budget bandit to prune tiling-smem after 2 consecutive fails, got %q", rec2.Family)
	}

	// ShortBudget=false preserves legacy +100.0 unvisited sweep behavior.
	std := NewBandit()
	std.Observe("tiling-smem", 15.0, true)
	recStd := std.RecommendNext(arch, []int{1}, nil, nil, nil, families)
	if recStd.Family == "tiling-smem" {
		t.Fatalf("expected standard bandit to still explore unvisited families first, got %q", recStd.Family)
	}
}

func TestApplyOptimizeDefaultsShortBudget(t *testing.T) {
	cfg := OptimizeConfig{ShortBudget: true}
	applyOptimizeDefaults(&cfg)
	if cfg.Strategy != StrategySingleTree {
		t.Fatalf("expected StrategySingleTree, got %q", cfg.Strategy)
	}
	if cfg.MaxRepairAttempts != 1 {
		t.Fatalf("expected MaxRepairAttempts=1, got %d", cfg.MaxRepairAttempts)
	}
}
