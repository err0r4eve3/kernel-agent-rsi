package search

import (
	"context"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func experienceRun(t *testing.T) (*optimizeRun, *store.DB) {
	t.Helper()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	r := negOptRun(t)
	r.lh = newLongHorizonEngine(context.Background(), db, "camp", "", 2)
	r.lh.deferGains = true
	return r, db
}

func addStep(t *testing.T, r *optimizeRun, id, parent, family string, gain float64, confirmed *bool) *Candidate {
	t.Helper()
	p := filepath.Join(r.outDir, id)
	mustWrite(t, p, id+" source\n")
	r.arch.Record(Candidate{ID: id, ParentID: parent, Family: family, SourcePath: p, Valid: true, SpeedupPct: gain, Verdict: "GAIN"}, id)
	c := r.arch.byID[id]
	c.Confirmed = confirmed
	return c
}

func gainEdges(t *testing.T, db *store.DB) map[string]float64 {
	t.Helper()
	edges, err := db.QueryExperienceEdges(context.Background(), "", "", "gain", 64)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]float64{}
	for _, e := range edges {
		if _, dup := out[e.Strategy]; dup {
			t.Errorf("family %s is credited twice", e.Strategy)
		}
		out[e.Strategy] = 100 * e.SOLDelta
	}
	return out
}

func wantGains(t *testing.T, got, want map[string]float64) {
	t.Helper()
	for fam, g := range want {
		if math.Abs(got[fam]-g) > 0.01 {
			t.Errorf("%s: want a gain of %.2f%%, got %.2f%%", fam, g, got[fam])
		}
	}
	if len(got) != len(want) {
		t.Errorf("want %v, got %v", want, got)
	}
}

// 70% came from fusion and 0.5 points from unroll, so unroll must not be remembered as a 70% family.
func TestConfirmedGainIsSharedAlongTheLineage(t *testing.T) {
	t.Parallel()
	yes, no := true, false
	confirm := func(r *optimizeRun, c *Candidate, gain float64) {
		c.Confirmed, c.ConfirmGainPct = &yes, &gain
		r.storeConfirmedGain(context.Background(), c)
	}

	r, db := experienceRun(t)
	addStep(t, r, "a", "root", "tiling", 70, nil)
	c := addStep(t, r, "b", "a", "unroll", 70.5, nil)
	confirm(r, c, 70.5)
	wantGains(t, gainEdges(t, db), map[string]float64{"tiling": 70, "unroll": 100 * (1 - 29.5/30)})

	// The steps together never claim more than the re-test measured.
	r, db = experienceRun(t)
	addStep(t, r, "a", "root", "tiling", 50, nil)
	c = addStep(t, r, "b", "a", "unroll", 75, nil)
	confirm(r, c, 60)
	got := gainEdges(t, db)
	if total := 100 * (1 - (1-got["tiling"]/100)*(1-got["unroll"]/100)); math.Abs(total-60) > 0.01 || got["tiling"] <= 0 || got["unroll"] <= 0 {
		t.Errorf("want steps that multiply to 60%%, got %v", got)
	}

	// A refuted ancestor gets nothing, and an ancestor confirmed earlier is not credited again.
	r, db = experienceRun(t)
	old := addStep(t, r, "a", "root", "tiling", 50, &yes)
	g := 50.0
	old.ConfirmGainPct = &g
	addStep(t, r, "b", "a", "refuted", 55, &no)
	c = addStep(t, r, "c", "b", "unroll", 75, nil)
	confirm(r, c, 75)
	wantGains(t, gainEdges(t, db), map[string]float64{"unroll": 50})

	// A staged parent was never accepted, so its part belongs to the step that made it work.
	r, db = experienceRun(t)
	addStep(t, r, "a", "root", "staged", 20, nil).Valid = false
	c = addStep(t, r, "b", "a", "unroll", 50, nil)
	confirm(r, c, 50)
	wantGains(t, gainEdges(t, db), map[string]float64{"unroll": 50})
}

func TestUnconfirmedModeStoresTheStepGain(t *testing.T) {
	t.Parallel()
	r, db := experienceRun(t)
	r.lh.deferGains = false
	var sum OptimizeSummary
	r.lh.Observe(context.Background(), Candidate{ID: "b", ParentID: "a", Family: "unroll", Valid: true, SpeedupPct: 70.5, ParentDeltaPct: 1.7}, "a", "b", "", nil, &sum)
	wantGains(t, gainEdges(t, db), map[string]float64{"unroll": 1.7})
}

// A measurement without a decision says nothing about the family.
func TestUndecidedMeasurementIsNoFailure(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for verdict, wantFail := range map[string]bool{
		"NOISY": false, "CHECK_MEASUREMENT": false, "INCONCLUSIVE": false, "CONTROL_ONLY": false,
		"REGRESSION": true, "INCORRECT": true,
	} {
		r, db := experienceRun(t)
		var sum OptimizeSummary
		r.lh.storeGain(ctx, Candidate{ID: "g", ParentID: "root", Family: "tiling", SpeedupPct: 10, Valid: true}, "slow", "fast", &sum)
		for i := 0; i < 3; i++ {
			r.lh.RecallForMode(ctx, "tiling", "q2")
			r.lh.Observe(ctx, Candidate{ID: "n", ParentID: "root", Family: "tiling", Verdict: verdict, SpeedupPct: -9}, "a", "b", "", nil, &sum)
		}
		fails := 0
		for _, outcome := range []string{"fail", "loss"} {
			edges, err := db.QueryExperienceEdges(ctx, "", "", outcome, 64)
			if err != nil {
				t.Fatal(err)
			}
			fails += len(edges)
		}
		pairs, err := db.QuerySlowFastPairs(ctx, "", "tiling", "", 8)
		if err != nil {
			t.Fatal(err)
		}
		hint := r.lh.RecallForMode(ctx, "tiling", "q2")
		if (fails > 0) != wantFail || (len(pairs) == 0) != wantFail || strings.Contains(strings.ToLower(hint), "avoid") != wantFail {
			t.Errorf("%s: want failure=%v, got %d failure edges, %d active pairs, hint %q", verdict, wantFail, fails, len(pairs), hint)
		}
	}
}

// The loop's GAIN stays in the append-only ledger, but no reader may learn from it after a failed re-test.
