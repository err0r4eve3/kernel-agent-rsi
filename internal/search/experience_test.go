package search

import (
	"context"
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
	return r, db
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
		for i := 0; i < 3; i++ {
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
		hint := r.lh.RecallForMode(ctx, "tiling", "q2")
		if (fails > 0) != wantFail || strings.Contains(strings.ToLower(hint), "avoid") != wantFail {
			t.Errorf("%s: want failure=%v, got %d failure edges, hint %q", verdict, wantFail, fails, hint)
		}
	}
}

// The loop's GAIN stays in the append-only ledger, but no reader may learn from it after a failed re-test.
