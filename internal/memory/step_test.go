package memory

import (
	"math"
	"testing"
)

// A refuted parent is no baseline: the child is measured against the nearest accepted ancestor.
func TestStepSkipsARefutedParent(t *testing.T) {
	t.Parallel()
	step := func(parent, gain string) map[string]string {
		return map[string]string{ParentEpisodeKey: parent, StepGainKey: gain}
	}
	eps := []Episode{
		{ID: "g", Verdict: "GAIN"}, // 10% against the root
		{ID: "p", Verdict: "GAIN", Metadata: step("g", "20")},
		{ID: "c", Verdict: "GAIN", Metadata: step("p", "-5")},
		{ID: "q", Verdict: "GAIN"},
		{ID: "d", Verdict: "GAIN", Metadata: step("q", "-6")},
		{ID: "k", Verdict: "GAIN", Metadata: step("g", "-3")},
		{ID: "p-retest", Verdict: "NOISY", Metadata: map[string]string{SupersedesKey: "p"}},
		{ID: "q-retest", Verdict: "NOISY", Metadata: map[string]string{SupersedesKey: "q"}},
	}
	got := map[string]Episode{}
	for _, ep := range EffectiveEpisodes(eps) {
		got[ep.ID] = ep
	}
	if g, ok := got["c"].StepGainPct(); !ok || math.Abs(g-16) > 1e-6 || got["c"].Metadata[ParentEpisodeKey] != "g" || got["c"].StepVerdict() != "GAIN" {
		t.Errorf("c: want 16%% against g, got %v %v", g, got["c"].Metadata)
	}
	if _, ok := got["d"].StepGainPct(); ok || got["d"].StepVerdict() != "GAIN" {
		t.Errorf("d: want the root as its baseline, got %v", got["d"].Metadata)
	}
	if got["k"].StepVerdict() != "REGRESSION_VS_PARENT" {
		t.Errorf("k: an accepted parent stays the baseline, got %v", got["k"].Metadata)
	}
	if eps[2].Metadata[ParentEpisodeKey] != "p" || eps[4].Metadata[StepGainKey] != "-6" {
		t.Error("the ledger records must not change")
	}
}

func TestSpeedupAndReductionAreInverse(t *testing.T) {
	t.Parallel()
	if r, ok := SpeedupFromReductionPct(50); !ok || r != 2 {
		t.Errorf("half the latency is %vx, want 2x", r)
	}
	if _, ok := SpeedupFromReductionPct(100); ok {
		t.Error("no latency at all has no speedup")
	}
	if p := ReductionPctFromSpeedup(2); p != 50 {
		t.Errorf("2x is a reduction of %v%%, want 50%%", p)
	}
	if p := ReductionPctFromSpeedup(0); p != 0 {
		t.Errorf("an unknown ratio gives %v%%", p)
	}
}

func TestIsUndecidedVerdict(t *testing.T) {
	t.Parallel()
	for _, v := range []string{"CONTROL_ONLY", "INCONCLUSIVE", "NOISY", "CHECK_MEASUREMENT", " noisy "} {
		if !IsUndecidedVerdict(v) {
			t.Errorf("IsUndecidedVerdict(%q)=false want true", v)
		}
	}
	for _, v := range []string{"GAIN", "NO_GAIN", "REGRESSION", "INCORRECT", ""} {
		if IsUndecidedVerdict(v) {
			t.Errorf("IsUndecidedVerdict(%q)=true want false", v)
		}
	}
}
