package funnel

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// The recorded verdict must follow the promotion decision, not the order of the cases.
func TestEpisodeVerdictFollowsThePromotionDecision(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	for _, tc := range []struct {
		name   string
		passed bool
		cases  []string
		want   string
	}{
		{"noisy-after-gain", false, []string{"GAIN", "NOISY"}, "NOISY"},
		{"gain-after-noisy", false, []string{"NOISY", "GAIN"}, "NOISY"},
		{"no-net-gain", false, []string{"GAIN", "GAIN"}, "INCONCLUSIVE"},
		{"passed-gain-first", true, []string{"GAIN", "INCONCLUSIVE"}, "GAIN"},
		{"passed-gain-last", true, []string{"INCONCLUSIVE", "GAIN"}, "GAIN"},
		{"mixed", false, []string{"GAIN", "REGRESSION"}, "MIXED"},
		{"regression", false, []string{"INCONCLUSIVE", "REGRESSION"}, "REGRESSION"},
		{"bad", false, []string{"GAIN", "CHECK_MEASUREMENT"}, "CHECK_MEASUREMENT"},
		{"incorrect", false, []string{"REGRESSION", "INCORRECT"}, "INCORRECT"},
	} {
		rep := ScreenReport{StageReached: "T2", Passed: tc.passed}
		for i, v := range tc.cases {
			rep.Verdicts = append(rep.Verdicts, verify.VerdictResult{Case: i, Verdict: v})
		}
		cfg := ScreenConfig{MemoryStore: mem, EpisodeID: tc.name, Family: "f", ControlPath: "c", CandidatePath: "d"}
		recordEpisodeIfEnabled(&cfg, &rep, "a", "b", nil)
		ep, ok, err := mem.GetEpisode(tc.name)
		if err != nil || !ok || ep.Verdict != tc.want {
			t.Errorf("%s: want %s, got %q (ok=%v err=%v)", tc.name, tc.want, ep.Verdict, ok, err)
		}
	}
}

func TestEpisodeMetadataPreservesParentIDOnFailure(t *testing.T) {
	cfg := ScreenConfig{
		Parent: &EpisodeParent{EpisodeID: "ep-parent-1", GainPct: 5.0},
	}
	rep := ScreenReport{StageReached: "T1", ErrorStage: "compile", Passed: false}
	meta := episodeMetadata(&cfg, &rep)
	if got := meta[memory.ParentEpisodeKey]; got != "ep-parent-1" {
		t.Fatalf("expected ParentEpisodeKey preserved on compile failure, got %q", got)
	}
}

func TestCheckPhysicsRecomputesAggregateUQAndMarkdown(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	tmp := t.TempDir()
	candUs := 1.0
	ctrlUs := 10.0
	red := 90.0
	s := screenRun{
		cfg: ScreenConfig{
			Verifier:    vc,
			OutputDir:   tmp,
			UQStateFile: tmp + "/uq.json",
			CaseSpecs: map[int]CasePhysicsSpec{
				1: {Bytes: 1_000_000_000, BandwidthGbps: 100.0}, // 10000us floor >> 1us measured
			},
		},
		t1Rejected: true,
		rep: ScreenReport{
			StageReached: "T2",
			Passed:       true,
			Verdicts: []verify.VerdictResult{
				{Case: 1, Verdict: "GAIN", ControlUs: &ctrlUs, CandidateUs: &candUs, MeanReductionPct: &red, NPairs: 4},
			},
		},
	}
	agg := AggregateVerdictsWithMode(s.rep.Verdicts, nil, "")
	s.applyAggregate(agg)
	if !s.checkPhysics() {
		t.Fatal("expected checkPhysics to flag suspiciously fast candidate")
	}
	s.vres.Verdicts = append([]verify.VerdictResult(nil), s.rep.Verdicts...)
	newAgg := AggregateVerdictsWithMode(s.rep.Verdicts, nil, "")
	s.rep.PromotionStats.AuditFalseNegatives = 0
	s.vres.Markdown = renderVerdictMarkdown(s.rep.Verdicts, "VERDICT")
	hasGain, hasBad := s.applyAggregate(newAgg)
	s.updateUQ(hasGain, hasBad)
	if s.rep.Passed || hasGain || !hasBad || s.rep.Aggregate.HasGain || !s.rep.Aggregate.HasBad {
		t.Fatalf("post-physics aggregate mismatch: passed=%v hasGain=%v hasBad=%v agg=%+v", s.rep.Passed, hasGain, hasBad, s.rep.Aggregate)
	}
	if !strings.Contains(s.vres.Markdown, "`CHECK_MEASUREMENT`") || strings.Contains(s.vres.Markdown, "`GAIN`") {
		t.Fatalf("VERDICT.md not updated after physics override:\n%s", s.vres.Markdown)
	}
	ust := loadUQState(s.cfg.UQStateFile)
	if len(ust.AuditLosses) != 1 || ust.AuditLosses[0] != 0.0 {
		t.Fatalf("expected UQ fnLoss=0 after physics veto, got %+v", ust.AuditLosses)
	}
}
