package search

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// dropoutRun searches with one two-hunk candidate and returns the reported best source.
// bench sets $us from the source "$1"; $n is the number of timing samples (4 in T1, 6 in T2).
func dropoutRun(t *testing.T, cli, bench string) (string, OptimizeSummary) {
	t.Helper()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.txt")
	_ = os.WriteFile(ctrl, []byte("a\nb\nc\nd\ne\n"), 0o644)
	script := `n="$2"; f1=0; f2=0; grep -q FAST1 "$1" && f1=1; grep -q FAST2 "$1" && f2=1; ` + bench +
		`; s=""; i=0; while [ $i -lt "$n" ]; do s="$s${s:+,}$us.$((i % 2))"; i=$((i+1)); done; ` +
		`printf '{"samples_us":[%s],"pre_call_flushes":%s}\n' "$s" "$n"`
	sb, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", script, "sh", "{source}", "{samples}"},
	})
	spec := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(spec, sb, 0o644)
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath: ctrl, Cases: []int{1}, Strategy: StrategyHillClimb, Budget: 1,
		Proposer: &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
			return ProposalResponse{CandidateSource: "a\nFAST1\nc\nFAST2\ne\n", Family: "two-hunks"}
		}},
		Adapter:  &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", spec}},
		Verifier: v, OutputDir: filepath.Join(tmp, "opt"), SkipT0: true,
		PairedProcs: 4, PairedSamples: 6, TimingMode: "warm", DisableEarlyStop: true, EnableDropout: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if sum.Best == nil {
		t.Fatal("no best candidate")
	}
	src, err := os.ReadFile(sum.Best.SourcePath)
	if err != nil {
		t.Fatal(err)
	}
	return string(src), sum
}

// Dropout must never trade a faster kernel for a shorter one.
func TestDropoutKeepsHunksThatMatter(t *testing.T) {
	cli := buildCLIForSearch(t)
	// FAST1 saves 400 us of 1000 and FAST2 another 50 us.
	const truth = `us=$((1000 - 400*f1 - 50*f2)); `
	for name, bench := range map[string]string{
		// T1 reads every candidate 10% faster than T2 does, so a T1 gain is not comparable to a T2 gain.
		"T1 has another offset than T2": truth + `[ "$n" = 4 ] && [ $f1$f2 != 00 ] && us=$((us * 9 / 10))`,
		// T1 cannot see the 50 us at all.
		"T1 is blind to the hunk": truth + `[ "$n" = 4 ] && [ $f1 = 1 ] && us=550`,
	} {
		t.Run(name, func(t *testing.T) {
			src, sum := dropoutRun(t, cli, bench)
			if !strings.Contains(src, "FAST1") || !strings.Contains(src, "FAST2") {
				t.Fatalf("best %s lost a useful hunk:\n%s", sum.Best.ID, src)
			}
		})
	}
	t.Run("useless hunk is still dropped", func(t *testing.T) {
		src, sum := dropoutRun(t, cli, `us=$((1000 - 400*f1))`)
		if !strings.Contains(src, "FAST1") || strings.Contains(src, "FAST2") {
			t.Fatalf("best %s: want only FAST1:\n%s", sum.Best.ID, src)
		}
	})
}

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

// A candidate without a trustworthy timing says nothing about speed, so it must not produce a parent delta.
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

// Staging keeps a near miss as the next parent. An early-stopped candidate was too slow to finish T1, and
// its untimed 0% must not pass the regression limit.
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

// A merge that never got a valid timing must not count as a collapse against its parents.
func TestRejectedCrossoverHasNoParentDelta(t *testing.T) {
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	r := negOptRun(t)
	ctrl := filepath.Join(r.outDir, "kernel.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644)
	r.cfg.ControlPath, r.cfg.Verifier, r.cfg.SkipT0, r.cfg.PairedProcs = ctrl, v, true, 2
	r.cfg.Adapter = &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-synthetic"}}
	r.ext, r.cacheFile, r.sharedCache = ".json", filepath.Join(r.outDir, "t1.json"), filepath.Join(r.outDir, "shared")
	c := &candidateEval{id: "c", fam: "tiling", gainPct: 60}
	if err := r.evalCrossover(context.Background(), c, r.arch.byID["p"], `{"latency_us": 20.0, "jitter_pct": 0.2, "correct": false}`); err != nil {
		t.Fatal(err)
	}
	if st := r.bandit.Stats["tiling+fusion"]; st == nil || st.TotalReward != 0 || st.ConsecutiveFails != 1 {
		t.Fatalf("bandit stats %+v, want one failure with reward 0", st)
	}
}

// The re-test is the unbiased number, so it decides between two confirmed candidates.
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

// The router may send a shape to a variant only when that variant has a verified gain there.
func TestRouterIgnoresUnverifiedLatencies(t *testing.T) {
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	base := map[int]float64{1: 100, 2: 100}
	feats := [][]float64{{16}, {256}}
	for _, verdict := range []string{"INCORRECT", "CHECK_MEASUREMENT", "NOISY", "INCONCLUSIVE", "REGRESSION", "GAIN"} {
		t.Run(verdict, func(t *testing.T) {
			a := NewArchive(StrategyHillClimb, 3, 1, 4)
			a.Record(Candidate{ID: "root", Valid: true, CaseLatenciesUs: base}, "root")
			a.Record(Candidate{
				ID: "spec", ParentID: "root", SpeedupPct: 50,
				CaseLatenciesUs: map[int]float64{1: 60, 2: 40},
				CaseVerdicts:    map[int]string{1: "GAIN", 2: verdict},
			}, "spec")
			art, err := SynthesizeDispatchRouter(v, a, []int{1, 2}, feats, base, 4, "interpolate")
			if err != nil {
				t.Fatal(err)
			}
			pick := make(map[int]string)
			for i, f := range feats {
				for j, site := range art.Router.Sites {
					if d := site[0] - math.Log1p(f[0]); d < 1e-9 && d > -1e-9 {
						pick[i+1] = art.VariantIDs[art.Router.Winners[j]]
					}
				}
			}
			want1, want2 := "spec", "root"
			switch verdict {
			case "GAIN":
				want2 = "spec"
			case "INCORRECT": // a kernel that is wrong somewhere is not safe on interpolated shapes either
				want1 = "root"
			}
			if pick[1] != want1 || pick[2] != want2 {
				t.Fatalf("routes %v, want case 1 -> %s and case 2 -> %s", pick, want1, want2)
			}
		})
	}
}
