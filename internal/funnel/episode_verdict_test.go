package funnel

import (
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
