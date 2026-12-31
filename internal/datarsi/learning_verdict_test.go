package datarsi

import (
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestQuickOutcomesTeachLikeScores(t *testing.T) {
	for _, tc := range []struct{ quick, stage, score string }{
		{"FAIL_COMPILE", "compile", "COMPILE_ERROR"},
		{"FAIL_CHECK", "", "INCORRECT"},
		{"FAIL_CORNER_CHECK", "corner_check", "INCORRECT"},
		{"", "lint", "REJECTED_T0"},
		{"REJECTED_BY_EDIT_RULES", "T0", "REJECTED_T0"},
		{"", "stateful_integrity", "INCORRECT"},
		{"PASS_SLOWER", "", "REGRESSION"},
		{"PASS_SLOWER_THAN_PARENT", "", "REGRESSION_VS_PARENT"},
	} {
		v := learningVerdict(tc.quick, tc.stage)
		if v != tc.score {
			t.Errorf("%q at %q = %s, want %s", tc.quick, tc.stage, v, tc.score)
		}
		if immediateReward(v, 0, 0) >= 0 {
			t.Errorf("%s earns no penalty", tc.quick)
		}
		if tc.quick != "" && immediateReward(tc.quick, 0, 0) != immediateReward(tc.score, 0, 0) {
			t.Errorf("%s and %s earn different rewards", tc.quick, tc.score)
		}
		if verify.IsDisqualified(tc.quick, "") != (tc.quick != "" && verify.IsDisqualified(tc.score, "")) {
			t.Errorf("%s and %s differ as wrong candidates", tc.quick, tc.score)
		}
	}
}

func TestUnmaskedQuickWinIsNoGain(t *testing.T) {
	if r := immediateReward("PASS_FASTER", 1, 50); r != 0 {
		t.Errorf("an unconfirmed quick win earns %v", r)
	}
	if cls, _ := ClassifyFailure("PASS_FASTER", "", "", ""); cls != "" {
		t.Errorf("a quick win is filed as the failure %s", cls)
	}
}

func TestIngestNamesQuickResultsAndConvertsTheirRatios(t *testing.T) {
	ctx := t.Context()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	want := map[string]struct {
		result, verdict string
		pct             float64
		masked          bool
	}{
		"c-s0001": {`{"error_stage":"lint","errors":["rejected"]}`, "REJECTED_T0", 0, false},
		"c-s0002": {`{"verdict":"FAIL_COMPILE","error_stage":"compile"}`, "COMPILE_ERROR", 0, false},
		"c-s0003": {`{"verdict":"PASS_SLOWER","objective_speedup":0.8}`, "REGRESSION", -25, false},
		"c-s0005": {`{"error_stage":"lint","errors":["rejected"]}`, "REJECTED_T0", 0, false},
		"c-s0004": {`{"verdict":"PASS_FASTER","objective_speedup":2}`, "GAIN", 50, true}, // no score confirmed it
	}
	for _, id := range slices.Sorted(maps.Keys(want)) { // the store numbers submissions in insertion order
		w := want[id]
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{ID: id, CampaignID: "c", DedupKey: id, Purpose: "quick", ParentID: "root", SourceSHA256: id, SourceExt: ".c", Family: "fam" + id})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: w.result}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := IngestCampaignLedger(ctx, db, "", IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	trajs, err := ListTrajectories(ctx, db, "c")
	if err != nil {
		t.Fatal(err)
	}
	seen := 0
	for _, tr := range trajs {
		w, ok := want[tr.EpisodeID]
		if !ok {
			continue
		}
		seen++
		if tr.Verdict != w.verdict || math.Abs(tr.SpeedupPct-w.pct) > 1e-6 || tr.MaskSample != w.masked {
			t.Errorf("%s: verdict %s, %.2f%%, masked %t; want %+v", tr.EpisodeID, tr.Verdict, tr.SpeedupPct, tr.MaskSample, w)
		}
	}
	if seen != len(want) {
		t.Errorf("stored %d of %d submissions", seen, len(want))
	}

	// One failed draft must not ban its whole family.
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c", Scope: "c"}); err != nil {
		t.Fatal(err)
	}
	rows, err := db.Raw().QueryContext(ctx, `SELECT content FROM playbook_bullets WHERE section IN ('anti-strategy','pitfall')`)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	for rows.Next() {
		var c string
		if err := rows.Scan(&c); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(c, "fam") || strings.Contains(c, "measurement_invalid") {
			t.Errorf("a quick draft made a warning: %s", c)
		}
	}
	if err := rows.Err(); err != nil {
		t.Fatal(err)
	}
}
