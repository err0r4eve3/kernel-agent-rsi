package search

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// A quick run at 0.996x of its parent was a PASS_FASTER, went on to a paid score, and came back as a regression.
func TestAQuickWinnerIsNotSlowerThanItsParent(t *testing.T) {
	t.Parallel()
	for us, want := range map[float64]string{49: "PASS_FASTER", 50: "PASS_FASTER", 50.2: "PASS_SLOWER_THAN_PARENT"} {
		r := &optimizeRun{cfg: OptimizeConfig{Cases: []int{1}}}
		res := r.quickEvalReport("", []int{1}, caseMeasurements{
			results: map[int]adapter.MeasureResult{1: {Correct: true, MedianUs: &us}},
		}, map[int]float64{1: 100}, "s0001", map[int]float64{1: 50})
		if res["verdict"] != want {
			t.Errorf("%.1f us, parent 50 us, baseline 100 us: %v, want %s", us, res["verdict"], want)
		}
	}
}

// A strategy that no sweep knows ran the full grid, and the report gave the grid the name that the user wrote.
func TestTheTunerRefusesAnUnknownStrategy(t *testing.T) {
	t.Parallel()
	tmpl := filepath.Join(t.TempDir(), "k.py")
	mustWrite(t, tmpl, "BLOCK = {{BLOCK}}\n")
	rep, err := RunAutotune(TuneConfig{
		TemplatePath: tmpl, ControlPath: tmpl, OutputDir: t.TempDir(),
		Space: TuneSpace{Strategy: "bayes", Params: map[string][]string{"BLOCK": {"32", "64"}}},
	})
	if err == nil || !strings.Contains(err.Error(), `"bayes"`) || len(rep.Trials) != 0 {
		t.Errorf("report %+v, error %v", rep, err)
	}
}

// The first hint of a campaign came from the memory of a card with another wave width.
func TestTheFirstHintKnowsTheWaveWidthOfTheCard(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	for _, pair := range []store.SlowFastPair{
		{WaveWidth: 32, AfterSlice: "BLOCK=32_LANES"},
		{WaveWidth: 64, AfterSlice: "BLOCK=64_LANES"},
	} {
		pair.BottleneckTag, pair.ArchTag, pair.BeforeSlice, pair.Verified, pair.MonotoneAllShapes = "tiling", "gfx1100", "BLOCK=1", true, true
		id := "c-" + pair.AfterSlice
		if err := db.CreateCampaign(ctx, store.Campaign{ID: id, State: "active"}); err != nil {
			t.Fatal(err)
		}
		if _, err := db.PromoteGain(ctx, store.GainPromotion{CampaignID: id, EvidenceID: "e-" + id, PairOnly: true, Pair: pair}); err != nil {
			t.Fatal(err)
		}
	}
	r := negOptRun(t)
	r.campaignID = "c-first"
	r.cfg.Store = db
	r.cfg.ArchSpec = &verify.ArchSpec{Name: "gfx1100", WarpSize: new(uint64(32))}
	r.initLongHorizon(ctx)
	if hint := r.lh.activeHint; !strings.Contains(hint, "32_LANES") || strings.Contains(hint, "64_LANES") {
		t.Errorf("hint of a card with 32 lanes: %s", hint)
	}
}

// The advice to avoid a family did not say which submission had shown it.
func TestAnAntiStrategyNamesItsSubmission(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	r := negOptRun(t)
	r.campaignID = "c-anti"
	if err := db.CreateCampaign(ctx, store.Campaign{ID: r.campaignID, State: "active"}); err != nil {
		t.Fatal(err)
	}
	r.cfg.Store = db
	r.cfg.ArchSpec = &verify.ArchSpec{Name: "gfx1100"}
	r.initLongHorizon(ctx)
	ctrlUs, candUs := 100.0, 150.0
	c := &candidateEval{
		snap: loopSnapshot{iter: 1, parentID: "root", parentSource: "root"}, fam: "tiling", id: "s0007", src: "child",
		path: filepath.Join(r.outDir, "c.txt"), outcome: &evalOutcome{},
		rep: funnel.ScreenReport{StageReached: "T2", Verdicts: []verify.VerdictResult{{Case: 1, Verdict: "REGRESSION", ControlUs: &ctrlUs, CandidateUs: &candUs}}},
	}
	r.scoreCandidate(ctx, c)
	r.recordCandidate(ctx, c)
	bullets, err := db.ListActivePlaybookBullets(ctx, r.campaignID, 10)
	if err != nil || len(bullets) != 1 {
		t.Fatalf("bullets %+v, %v", bullets, err)
	}
	if b := bullets[0]; b.LastCampaignID != r.campaignID || b.LastSubmissionID != "s0007" {
		t.Errorf("source %q of %q: %s", b.LastSubmissionID, b.LastCampaignID, b.Content)
	}
}
