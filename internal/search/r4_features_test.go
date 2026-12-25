package search

import (
	"strings"
	"testing"
)

func TestBestFallbackForConfirmRescueLogic(t *testing.T) {
	a := NewArchive(Strategy("map-elites"), 4, 1, 0)
	a.Record(Candidate{ID: "root", Valid: true, Verdict: "CONTROL_ONLY", SpeedupPct: 0}, "root")
	a.Record(Candidate{
		ID: "noisy-bad", Valid: false, Verdict: "NOISY", SpeedupPct: 40,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "REGRESSION"},
	}, "bad")
	a.Record(Candidate{
		ID: "noisy-good", Valid: false, Verdict: "NOISY", SpeedupPct: 35.2,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "GAIN", 3: "NOISY"},
	}, "good")
	fb := a.BestFallbackForConfirm()
	if fb == nil || fb.ID != "noisy-good" {
		t.Fatalf("expected noisy-good fallback candidate, got %+v", fb)
	}
}

func TestPurePyTorchRootSweepRejected(t *testing.T) {
	r := &optimizeRun{ext: ".py"}
	c := &candidateEval{
		snap: loopSnapshot{
			parentID:     "root",
			parentSource: "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x * 2\n",
		},
		prop: ProposalResponse{
			TuneSpace: &TuneSpace{Params: map[string][]string{"BLOCK": {"64", "128"}}},
		},
	}
	res := r.materialize(c)
	if res != attemptRepair {
		t.Fatalf("expected attemptRepair when sweeping pure PyTorch root, got %v", res)
	}
	if !strings.Contains(c.diagTrace, "pure PyTorch root") {
		t.Fatalf("expected diagnostic explaining root sweep rejection, got %q", c.diagTrace)
	}
}

func TestDiffHunksAndRevert(t *testing.T) {
	parent := "a\nb\nc\nd\ne\n"
	cand := "a\nB\nc\nD\ne\n"
	pLines, cLines, hunks := computeDiffHunks(parent, cand)
	if len(hunks) != 2 {
		t.Fatalf("expected 2 hunks, got %d: %+v", len(hunks), hunks)
	}
	rev := revertHunk(pLines, cLines, hunks[1])
	if rev != "a\nB\nc\nd\ne\n" {
		t.Fatalf("unexpected reverted source: %q", rev)
	}
}
