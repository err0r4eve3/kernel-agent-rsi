package funnel

import (
	"slices"
	"testing"
)

// A re-test settles only the screen with the same run, control, candidate, cases and protocol.
func TestReplayMatchesRetestByFullIdentity(t *testing.T) {
	t.Parallel()
	vc := newVerifier(t)
	cfg, _ := scriptedScreen(t, vc, true, "gain", 0)
	if rep, err := RunScreen(cfg); err != nil || !rep.Passed {
		t.Fatalf("screen: %+v %v", rep, err)
	}
	confirm := cfg
	confirm.Confirmation, confirm.EpisodeID, confirm.Seed = true, "confirm-e1", cfg.Seed+1000003
	if _, err := RunScreen(confirm); err != nil {
		t.Fatal(err)
	}
	recs, err := LoadRecording(cfg.RecordFile)
	if err != nil || len(recs) != 2 {
		t.Fatal(err, len(recs))
	}
	screen, pass := recs[0], recs[1]
	fail := pass
	fail.Passed, fail.Rows = false, nil

	with := func(change func(*ScreenRecord)) ScreenRecord {
		r := fail
		change(&r)
		return r
	}
	other := []ScreenRecord{
		with(func(r *ScreenRecord) { r.ControlSHA256 = "other" }),
		with(func(r *ScreenRecord) { r.CandidateSHA256 = "other" }),
		with(func(r *ScreenRecord) { r.Run = "other" }),
		with(func(r *ScreenRecord) { r.Cases = []int{99} }),
		with(func(r *ScreenRecord) { r.Protocol = "other" }),
	}
	outcome := func(records ...ScreenRecord) ReplayPolicyReport {
		t.Helper()
		rep, err := Replay(vc, records, DefaultReplayPolicies()[:1])
		if err != nil {
			t.Fatal(err)
		}
		return rep.Policies[0]
	}
	check := func(name string, confirmed, refuted, untested int, retests ...ScreenRecord) {
		t.Helper()
		for range 2 {
			p := outcome(append([]ScreenRecord{screen}, retests...)...)
			if p.ConfirmedPasses != confirmed || p.RefutedPasses != refuted || p.UntestedPasses != untested {
				t.Errorf("%s: %+v", name, p)
			}
			slices.Reverse(retests)
		}
	}
	check("own re-test", 1, 0, 0, append([]ScreenRecord{pass}, other...)...)
	check("foreign re-tests only", 0, 0, 1, other...)
	check("agreeing re-tests", 0, 1, 0, fail, fail)
	check("contradicting re-tests", 0, 0, 1, pass, fail)

	legacy, legacyPass := screen, pass
	legacy.Run, legacy.Cases, legacy.Protocol = "", nil, ""
	legacyPass.Run, legacyPass.Cases, legacyPass.Protocol = "", nil, ""
	if p := outcome(legacy, legacyPass); p.UntestedPasses != 1 || p.Outcomes[0].Confirmed != nil {
		t.Errorf("legacy records were matched: %+v", p)
	}

	// A policy that wants more pairs than were recorded is not comparable.
	short := screen
	short.Passed = false
	rep, err := Replay(vc, []ScreenRecord{short}, []ReplayPolicy{{Name: "greedy", Rule: RuleGuardrail, GuardrailPct: 3, Looks: []int{64}}})
	if err != nil {
		t.Fatal(err)
	}
	p := rep.Policies[0]
	if p.OutOfData != 1 || len(p.Outcomes) != 1 || p.Passed+p.ConfirmedPasses+p.RefutedPasses+p.UntestedPasses+p.Changed != 0 {
		t.Errorf("out-of-data replay counted: %+v", p)
	}
}
