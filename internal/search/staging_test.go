package search

import "testing"

func TestArchiveStagingLifecycle(t *testing.T) {
	a := NewArchive(StrategyMAPElites, 2, 2, 4)
	a.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Valid: true}, "src0")
	a.Record(Candidate{ID: "c1", ParentID: "root", SourcePath: "c1", SpeedupPct: -4.0, Verdict: "REGRESSION", Valid: false}, "src1")

	if !a.StageCandidate("c1", 2, "REGRESSION", true) {
		t.Fatalf("expected StageCandidate to succeed")
	}
	if p := a.PeekActiveStaged(); p == nil || p.ID != "c1" || p.StagingRemaining != 2 {
		t.Fatalf("unexpected PeekActiveStaged: %+v", p)
	}
	if !a.PromoteStagedParent("c1") {
		t.Fatalf("expected PromoteStagedParent to return true")
	}
	if p := a.PeekActiveStaged(); p != nil {
		t.Fatalf("expected no active staged after promotion, got %+v", p)
	}

	a.Record(Candidate{ID: "c2", ParentID: "root", SourcePath: "c2", SpeedupPct: -2.0, Verdict: "REGRESSION", Valid: false}, "src2")
	a.StageCandidate("c2", 1, "REGRESSION", false)
	a.byID["c2"].StagingRemaining = 0
	if pruned := a.PruneExpiredStaged(); pruned != 1 {
		t.Fatalf("expected 1 pruned expired candidate, got %d", pruned)
	}
	if p := a.PeekActiveStaged(); p != nil {
		t.Fatalf("expected nil after prune, got %+v", p)
	}
}
