package search

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func negOptRun(t *testing.T) *optimizeRun {
	t.Helper()
	r := &optimizeRun{
		cfg:        OptimizeConfig{Cases: []int{1}},
		arch:       NewArchive(StrategyHillClimb, 3, 1, 4),
		bandit:     NewBandit(),
		baselineUs: make(map[int]float64),
		outDir:     t.TempDir(),
		ctrlRaw:    []byte("root"),
	}
	r.arch.Record(Candidate{ID: "root", Family: "baseline", Valid: true}, "root")
	r.arch.Record(Candidate{ID: "p", ParentID: "root", Family: "fusion", Valid: true, SpeedupPct: 74}, "parent")
	return r
}

func TestUntimedCandidateHasNoParentDelta(t *testing.T) {
	ctrlUs, candUs := 100.0, 5.0
	timed := func(verdict string) funnel.ScreenReport {
		return funnel.ScreenReport{StageReached: "T2", Verdicts: []verify.VerdictResult{{Case: 1, Verdict: verdict, ControlUs: &ctrlUs, CandidateUs: &candUs}}}
	}
	for name, rep := range map[string]funnel.ScreenReport{
		"compile error":     {StageReached: "T1", ErrorStage: "compile", Reason: "T1 compile failed"},
		"early stop":        {StageReached: "T1", Reason: "T1 early-stopped at shape 3"},
		"incorrect":         timed("INCORRECT"),
		"check measurement": timed("CHECK_MEASUREMENT"),
	} {
		t.Run(name, func(t *testing.T) {
			r := negOptRun(t)
			c := &candidateEval{
				snap: loopSnapshot{iter: 1, parentID: "p", parentSource: "parent"},
				fam:  "tiling", id: "c", src: "child", path: filepath.Join(r.outDir, "c.txt"),
				outcome: &evalOutcome{}, rep: rep,
			}
			r.scoreCandidate(context.Background(), c)
			r.recordCandidate(context.Background(), c)
			if st := r.bandit.Stats["tiling"]; st == nil || st.TotalReward != 0 || st.ConsecutiveFails != 1 {
				t.Errorf("bandit stats %+v, want one failure with reward 0", st)
			}
			if d := r.arch.byID["c"].ParentDeltaPct; d != 0 {
				t.Errorf("archive stores a parent delta of %.1f%%", d)
			}
			if strings.Contains(r.lastOutcomeLine, "vs parent") {
				t.Errorf("the model is told a made-up delta: %q", r.lastOutcomeLine)
			}
		})
	}
}

func TestUntimedCandidateIsNotStaged(t *testing.T) {
	ctrlUs, candUs := 100.0, 104.0
	near := funnel.ScreenReport{StageReached: "T2", Verdicts: []verify.VerdictResult{{Case: 1, Verdict: "REGRESSION", ControlUs: &ctrlUs, CandidateUs: &candUs}}}
	stopped := funnel.ScreenReport{StageReached: "T1", Reason: "T1 early-stopped at shape 3"}
	for _, tc := range []struct {
		rep  funnel.ScreenReport
		want bool
	}{{near, true}, {stopped, false}} {
		r := negOptRun(t)
		c := &candidateEval{
			snap: loopSnapshot{iter: 1, parentID: "root", parentSource: "root"}, stagingTTL: 2,
			fam: "tiling", id: "c", src: "child", path: filepath.Join(r.outDir, "c.txt"),
			outcome: &evalOutcome{}, rep: tc.rep,
		}
		r.scoreCandidate(context.Background(), c)
		r.recordCandidate(context.Background(), c)
		if got := r.arch.PeekActiveStaged() != nil; got != tc.want {
			t.Errorf("%s: staged=%t, want %t", c.verdict, got, tc.want)
		}
	}
}

func TestBestConfirmedRanksByRetestGain(t *testing.T) {
	a := NewArchive(StrategyHillClimb, 3, 1, 4)
	yes, lucky, solid := true, 10.0, 28.0
	a.Record(Candidate{ID: "root", Valid: true}, "root")
	a.Record(Candidate{ID: "lucky", ParentID: "root", Valid: true, SpeedupPct: 31, Confirmed: &yes, ConfirmGainPct: &lucky}, "l")
	a.Record(Candidate{ID: "solid", ParentID: "root", Valid: true, SpeedupPct: 30, Confirmed: &yes, ConfirmGainPct: &solid}, "s")
	if b := a.BestConfirmed(); b.ID != "solid" {
		t.Fatalf("best is %s; its re-test gain is %.0f%% and the other one has %.0f%%", b.ID, *b.ConfirmGainPct, solid)
	}
}
