package search

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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
func TestFailedRetestCorrectsTheMemory(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.SkipChampionConfirm = false
	mem, err := memory.Open(filepath.Join(tmp, "mem"), cfg.Verifier)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	cfg.MemoryStore = mem
	cfg.Proposer = luckyProposer()
	s := runLimited(t, cfg)
	if s.Best.ID != "root" || s.Telemetry.ChampionConfirmRuns != 1 {
		t.Fatalf("the fixture must fail one re-test: best=%+v runs=%d", s.Best, s.Telemetry.ChampionConfirmRuns)
	}

	b := NewBandit()
	WarmStartBandit(context.Background(), b, mem, nil)
	if st := b.Stats["f1"]; st != nil && st.Gains > 0 {
		t.Errorf("the next run starts with a refuted gain: %+v", *st)
	}
	r := &optimizeRun{cfg: cfg}
	for _, ln := range r.historyLines("f1") {
		if strings.HasPrefix(ln, "GAIN") {
			t.Errorf("the prompt repeats a refuted gain: %s", ln)
		}
	}
	dr, err := rsi.Dream(mem, "after", rsi.DeterministicSynthesizer)
	if err != nil {
		t.Fatal(err)
	}
	_ = filepath.WalkDir(dr.StagingDir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if raw, _ := os.ReadFile(p); strings.Contains(string(raw), "Verified Gains") {
				t.Errorf("%s lists a refuted gain as verified", p)
			}
		}
		return nil
	})
	hits, err := mem.Recall("f1", 5)
	if err != nil || len(hits) != 1 || !strings.HasSuffix(hits[0].ID, "-retest") {
		t.Errorf("text search must return only the correction, got %+v err=%v", hits, err)
	}
	idx, err := mem.ClosedIndex(memory.ClosedIndexOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range idx.Entries {
		if e.Verdict == "GAIN" {
			t.Errorf("the coverage index still counts %s as a gain", e.ID)
		}
	}
	out := filepath.Join(tmp, "rlvr.jsonl")
	if _, err := mem.ExportRLVR(memory.RLVRExportOptions{OutPath: out}); err != nil {
		t.Fatal(err)
	}
	if raw, _ := os.ReadFile(out); len(raw) == 0 || strings.Contains(string(raw), `"verdict":"GAIN"`) {
		t.Errorf("the training export rewards a refuted gain: %s", raw)
	}
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ing, err := datarsi.IngestMemoryStore(context.Background(), db, mem, datarsi.IngestOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if ing.TotalIngested != 1 {
		t.Errorf("want only the corrected record as training data, got %+v", ing)
	}

	eps, _ := mem.ListEpisodes()
	if v, err := mem.VerifyEpisodes(); err != nil || len(eps) != 2 || eps[0].Verdict != "GAIN" || eps[1].Metadata["supersedes"] != eps[0].ID {
		t.Fatalf("want the original record plus one correction: %+v verify=%+v err=%v", eps, v, err)
	}
}

func TestCompileOnlySuccessIsNoFailure(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	mem, err := memory.Open(filepath.Join(tmp, "mem"), cfg.Verifier)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	for id, v := range map[string]string{"ok": "COMPILE_ONLY_OK", "bad": "COMPILE_ONLY_FAILED"} {
		if _, err := mem.AppendEpisode(memory.EpisodeInput{ID: id, Family: id, Verdict: v, Summary: v}); err != nil {
			t.Fatal(err)
		}
	}
	b := NewBandit()
	WarmStartBandit(context.Background(), b, mem, nil)
	if b.Stats["ok"] != nil && b.Stats["ok"].Attempts > 0 || b.Stats["bad"] == nil || b.Stats["bad"].TotalReward >= 0 {
		t.Errorf("want a penalty only for the failed compile, got ok=%+v bad=%+v", b.Stats["ok"], b.Stats["bad"])
	}
}

// Memory episodes time every candidate against the root, so the import needs the parent to credit a step.
func TestMemoryImportCreditsEachStep(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	cfg, tmp := lifecycleConfig(t)
	mem, err := memory.Open(filepath.Join(tmp, "mem"), cfg.Verifier)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	cfg.MemoryStore, cfg.Budget = mem, 3
	steps := [][3]string{{"tiling", "A 40", "A 20"}, {"unroll", "B 40", "B 38"}, {"slow", "B 38", "B 48"}}
	n := 0
	cfg.Proposer = &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		s := steps[n%len(steps)]
		n++
		return ProposalResponse{Family: s[0], CandidateSource: strings.Replace(req.ParentSource, s[1], s[2], 1)}
	}}
	runLimited(t, cfg)
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if _, err := datarsi.IngestMemoryStore(ctx, db, mem, datarsi.IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	trajs, err := datarsi.ListTrajectories(ctx, db, "c")
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]datarsi.Trajectory{}
	for _, tr := range trajs {
		got[tr.Family] = tr
	}
	for fam, want := range map[string]float64{"tiling": 20, "unroll": 2.5, "slow": 100 * (1 - 88.0/78)} {
		if math.Abs(got[fam].SpeedupPct-want) > 0.2 {
			t.Errorf("%s: want a step of %.2f%%, got %.2f%%", fam, want, got[fam].SpeedupPct)
		}
	}
	if got["slow"].Verdict != "REGRESSION_VS_PARENT" || got["unroll"].Verdict != "GAIN" {
		t.Errorf("want slow refuted and unroll kept, got %s and %s", got["slow"].Verdict, got["unroll"].Verdict)
	}
	if b := got["unroll"].BeforeSlice; !strings.Contains(b, "A 20") || strings.Contains(got["unroll"].DiffHunk, "A 40") {
		t.Errorf("the step must be shown against its parent: before=%q diff=%q", b, got["unroll"].DiffHunk)
	}
	b := NewBandit()
	WarmStartBandit(ctx, b, mem, nil)
	if st := b.Stats["slow"]; st == nil || st.Gains != 0 {
		t.Errorf("warm start must not reward a step that is slower than its parent: %+v", st)
	}
}

// The merge beats c but not its partner p, so the memory must not keep it as a gain of the pair.
func TestCrossoverEpisodeComparesWithTheBetterParent(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	r := negOptRun(t)
	if r.cfg.MemoryStore, err = memory.Open(filepath.Join(r.outDir, "mem"), v); err != nil {
		t.Fatal(err)
	}
	defer r.cfg.MemoryStore.Close()
	ctrl := filepath.Join(r.outDir, "kernel.json")
	mustWrite(t, ctrl, `{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`)
	r.cfg.ControlPath, r.cfg.Verifier, r.cfg.SkipT0, r.cfg.PairedProcs = ctrl, v, true, 4
	r.cfg.Adapter = &adapter.Runner{BridgeCmd: []string{buildCLIForSearch(t), "adapter-synthetic"}}
	r.ext, r.cacheFile, r.sharedCache = ".json", filepath.Join(r.outDir, "t1.json"), filepath.Join(r.outDir, "shared")
	r.arch.Record(Candidate{ID: "c", ParentID: "root", Family: "tiling", Valid: true, SpeedupPct: 60}, "c")
	c := &candidateEval{id: "c", fam: "tiling", gainPct: 60}
	if err := r.evalCrossover(context.Background(), c, r.arch.byID["p"], `{"latency_us": 30.0, "jitter_pct": 0.2, "correct": true}`); err != nil {
		t.Fatal(err)
	}
	eps, err := r.cfg.MemoryStore.ListEpisodes()
	if err != nil || len(eps) != 1 {
		t.Fatalf("want one episode, got %+v err=%v", eps, err)
	}
	if g, ok := eps[0].StepGainPct(); !ok || g >= 0 || eps[0].Verdict != "GAIN" || eps[0].StepVerdict() != "REGRESSION_VS_PARENT" {
		t.Errorf("want a loss against p, got step %.2f verdict %s", g, eps[0].Verdict)
	}
}
