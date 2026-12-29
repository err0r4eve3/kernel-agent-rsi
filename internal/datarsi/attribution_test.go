package datarsi

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// curated imports a run summary and returns the experience edges by evidence node, plus the playbook text.
func curated(t *testing.T, candidates string) (map[string]store.ExperienceEdge, string) {
	t.Helper()
	ctx := context.Background()
	db := openTestDB(t)
	p := filepath.Join(t.TempDir(), "optimize-summary.json")
	if err := os.WriteFile(p, []byte(`{"run_id":"r","strategy":"beam","candidates":[{"id":"root","family":"baseline","verdict":"CONTROL_ONLY","valid":true},`+candidates+`]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestOptimizeSummary(ctx, db, p, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	edges, err := db.QueryExperienceEdges(ctx, "c", "", "", 64)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]store.ExperienceEdge{}
	for _, e := range edges {
		out[strings.TrimPrefix(e.EvidenceNodeID, "c:r:")] = e
	}
	res, err := db.AssembleActiveContext(ctx, store.ActiveContextRequest{CampaignID: "c", Scope: "c", MaxBytes: 8000, MaxPairs: 20, MaxPitfalls: 20, MaxBullets: 20})
	if err != nil {
		t.Fatal(err)
	}
	return out, res.Rendered
}

func trajectoryGains(t *testing.T, candidates string) map[string]Trajectory {
	t.Helper()
	ctx := context.Background()
	db := openTestDB(t)
	p := filepath.Join(t.TempDir(), "s.json")
	if err := os.WriteFile(p, []byte(`{"run_id":"r","candidates":[`+candidates+`]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := IngestOptimizeSummary(ctx, db, p, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	trajs, err := ListTrajectories(ctx, db, "c")
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]Trajectory{}
	for _, tr := range trajs {
		out[strings.TrimPrefix(tr.EpisodeID, "c:r:")] = tr
	}
	return out
}

func TestSummaryImportCreditsEachStep(t *testing.T) {
	t.Parallel()
	got := trajectoryGains(t, `
		{"id":"a","parent_id":"root","family":"tiling","verdict":"GAIN","speedup_pct":60,"valid":true},
		{"id":"b","parent_id":"a","family":"unroll","verdict":"GAIN","speedup_pct":61,"valid":true},
		{"id":"slow","parent_id":"a","family":"register","verdict":"GAIN","speedup_pct":50,"valid":true},
		{"id":"broken","parent_id":"a","family":"fusion","verdict":"COMPILE_ERROR","speedup_pct":0,"valid":false},
		{"id":"champ","parent_id":"a","family":"split","verdict":"GAIN","speedup_pct":80,"valid":true,"confirmed":true,"confirm_gain_pct":70},
		{"id":"staged","parent_id":"root","family":"layout","verdict":"INCONCLUSIVE","speedup_pct":20,"valid":false},
		{"id":"onstaged","parent_id":"staged","family":"vec","verdict":"GAIN","speedup_pct":50,"valid":true}`)
	// champ: the step is 50% in the loop, scaled by ln(1/0.3)/ln(1/0.2) from its re-test.
	champ := 100 * (1 - math.Exp(-math.Log(2)*math.Log(0.3)/math.Log(0.2)))
	for id, want := range map[string]float64{"a": 60, "b": 2.5, "slow": -25, "broken": 0, "champ": champ, "onstaged": 50} {
		tr, ok := got[id]
		if !ok {
			t.Errorf("%s: missing from imported trajectories", id)
			continue
		}
		if math.Abs(tr.SpeedupPct-want) > 0.01 {
			t.Errorf("%s: want a step of %.2f%%, got %.2f%%", id, want, tr.SpeedupPct)
		}
	}
	if got["slow"].Verdict != "REGRESSION_VS_PARENT" {
		t.Errorf("a step that is slower than its parent is no gain: %s", got["slow"].Verdict)
	}
}

func TestCurateLearnsOnlyFromDecisions(t *testing.T) {
	t.Parallel()
	edges, playbook := curated(t, `
		{"id":"good","parent_id":"root","family":"tiling","verdict":"GAIN","speedup_pct":60,"valid":true},
		{"id":"slow","parent_id":"good","family":"register","verdict":"GAIN","speedup_pct":50,"valid":true},
		{"id":"tiny","parent_id":"good","family":"unroll","verdict":"GAIN","speedup_pct":60.1,"valid":true},
		{"id":"refuted","parent_id":"root","family":"lucky","verdict":"GAIN","speedup_pct":30,"valid":false,"confirmed":false,"confirm_gain_pct":1},
		{"id":"noisy1","parent_id":"root","family":"prefetch","verdict":"NOISY","speedup_pct":1,"valid":false},
		{"id":"noisy2","parent_id":"root","family":"prefetch","verdict":"NOISY","speedup_pct":-9,"valid":false},
		{"id":"open","parent_id":"root","family":"fusion","verdict":"INCONCLUSIVE","speedup_pct":1,"valid":false},
		{"id":"check","parent_id":"root","family":"vec","verdict":"CHECK_MEASUREMENT","speedup_pct":90,"valid":false},
		{"id":"reg","parent_id":"root","family":"layout","verdict":"REGRESSION","speedup_pct":-20,"valid":false},
		{"id":"wrong","parent_id":"root","family":"split","verdict":"INCORRECT","speedup_pct":40,"valid":false}`)
	want := map[string]string{"good": "gain", "slow": "loss", "reg": "loss", "wrong": "fail"}
	for id, outcome := range want {
		if edges[id].Outcome != outcome {
			t.Errorf("%s: want outcome %s, got %q", id, outcome, edges[id].Outcome)
		}
	}
	for id, e := range edges {
		if want[id] == "" {
			t.Errorf("%s teaches %s about %s without a decision", id, e.Outcome, e.Strategy)
		}
	}
	for _, bad := range []string{"lucky", "prefetch", "other_failure", "register achieved"} {
		if strings.Contains(playbook, bad) {
			t.Errorf("the context mentions %q:\n%s", bad, playbook)
		}
	}
}
