package evo

import (
	"context"
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func testKernelSpace() Space {
	// Total combinatorial space > 1,000 when including conditional branches.
	return Space{
		Params: []ParamSpec{
			{Name: "ARCH_MODE", Type: ParamCategorical, Categories: []string{"gemm", "flash", "fused"}},
			{Name: "BLOCK_M", Type: ParamDiscrete, DiscreteVals: []float64{32, 64, 128, 256}},
			{Name: "NUM_WARPS", Type: ParamInt, Min: 2, Max: 16},
			{Name: "PREFETCH_RATIO", Type: ParamFloat, Min: 0.0, Max: 1.0},
			{
				Name: "SPLIT_KV",
				Type: ParamOneOf,
				Branches: map[string][]ParamSpec{
					"off": {
						{Name: "PERSISTENT", Type: ParamCategorical, Categories: []string{"yes", "no"}},
					},
					"on": {
						{Name: "NUM_SPLITS", Type: ParamDiscrete, DiscreteVals: []float64{2, 4, 8, 16}},
						{Name: "LSE_FUSED", Type: ParamCategorical, Categories: []string{"true", "false"}},
					},
				},
			},
		},
	}
}

func TestConditionalDNASpace(t *testing.T) {
	space := testKernelSpace()
	if err := space.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	rng := rand.New(rand.NewSource(7))
	dna := DNA{
		"ARCH_MODE":      "flash",
		"BLOCK_M":        float64(64),
		"NUM_WARPS":      float64(4),
		"PREFETCH_RATIO": 0.5,
		"SPLIT_KV":       "off",
		"PERSISTENT":     "yes",
		"NUM_SPLITS":     float64(16), // inactive garbage key
	}
	h1 := space.CanonicalHash(dna)
	dna["NUM_SPLITS"] = float64(2) // changing inactive key must not alter hash
	h2 := space.CanonicalHash(dna)
	if h1 != h2 {
		t.Fatalf("expected inactive branch key to be ignored in CanonicalHash: %s vs %s", h1, h2)
	}

	flat := space.FlattenActive(dna)
	if _, hasSplits := flat["NUM_SPLITS"]; hasSplits {
		t.Fatal("inactive param NUM_SPLITS must not appear in FlattenActive")
	}
	if flat["PERSISTENT"] != "yes" {
		t.Fatalf("expected PERSISTENT=yes, got %q", flat["PERSISTENT"])
	}

	// Mutate at rate=1.0 repeatedly; every child must contain only active branch keys.
	for i := 0; i < 40; i++ {
		child := space.mutate(rng, dna, 1.0)
		if child["SPLIT_KV"] == "on" {
			if _, ok := child["NUM_SPLITS"]; !ok {
				t.Fatal("expected NUM_SPLITS when SPLIT_KV=on")
			}
			if _, ok := child["PERSISTENT"]; ok {
				t.Fatal("stale PERSISTENT must be dropped when SPLIT_KV=on")
			}
		} else {
			if _, ok := child["PERSISTENT"]; !ok {
				t.Fatal("expected PERSISTENT when SPLIT_KV=off")
			}
			if _, ok := child["NUM_SPLITS"]; ok {
				t.Fatal("stale NUM_SPLITS must be dropped when SPLIT_KV=off")
			}
		}
	}
}

func syntheticKernelObjective(dna DNA) (float64, bool) {
	bm, _ := toFloat(dna["BLOCK_M"])
	nw, _ := toFloat(dna["NUM_WARPS"])
	pr, _ := toFloat(dna["PREFETCH_RATIO"])

	// Infeasible OOM / register spill region.
	if bm >= 256 && nw >= 12 {
		return -100, false
	}
	score := 0.0
	if dna["ARCH_MODE"] == "flash" {
		score += 15.0
	}
	score += 10.0 * math.Exp(-math.Pow((bm-128.0)/64.0, 2))
	score += 8.0 * math.Exp(-math.Pow((nw-8.0)/4.0, 2))
	score += 5.0 * math.Exp(-math.Pow((pr-0.65)/0.25, 2))
	if dna["SPLIT_KV"] == "on" {
		ns, _ := toFloat(dna["NUM_SPLITS"])
		if ns == 8 {
			score += 6.0
		}
		if dna["LSE_FUSED"] == "true" {
			score += 3.0
		}
	}
	return score, true
}

func TestEagleStrategyConvergenceAndStorePersistence(t *testing.T) {
	ctx := context.Background()
	space := testKernelSpace()
	opt, err := NewEagleOptimizer(space, EagleConfig{Seed: 123, WarmupTrials: 8})
	if err != nil {
		t.Fatalf("NewEagleOptimizer: %v", err)
	}

	const firstHalf = 45
	for i := 0; i < firstHalf; i++ {
		tid, fid, dna := opt.Suggest()
		obj, feas := syntheticKernelObjective(dna)
		opt.Update(tid, fid, dna, obj, feas)
	}

	dbPath := filepath.Join(t.TempDir(), "evo.sqlite")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	if err := opt.SaveToStore(ctx, db, "eagle-study"); err != nil {
		t.Fatalf("SaveToStore: %v", err)
	}

	opt2, err := NewEagleOptimizer(space, EagleConfig{Seed: 999, WarmupTrials: 8})
	if err != nil {
		t.Fatalf("NewEagleOptimizer(2): %v", err)
	}
	if err := opt2.LoadFromStore(ctx, db, "eagle-study"); err != nil {
		t.Fatalf("LoadFromStore: %v", err)
	}
	if opt2.poolSize() == 0 {
		t.Fatal("expected non-empty restored firefly pool")
	}

	for i := 0; i < 35; i++ {
		tid, fid, dna := opt2.Suggest()
		obj, feas := syntheticKernelObjective(dna)
		opt2.Update(tid, fid, dna, obj, feas)
	}
	best, ok := opt2.Best()
	if !ok || !best.Feasible {
		t.Fatalf("expected feasible best fly, got ok=%v best=%+v", ok, best)
	}
	if best.Objective < 34.0 {
		t.Fatalf("expected Eagle to converge near optimum (>34), got %.2f (%v)", best.Objective, space.FlattenActive(best.DNA))
	}

	// Compare against equal-budget pure random sampling baseline (averaged over 5 seeds).
	randMean := 0.0
	for s := int64(1); s <= 5; s++ {
		rng := rand.New(rand.NewSource(s))
		rBest := math.Inf(-1)
		for i := 0; i < 80; i++ {
			obj, feas := syntheticKernelObjective(space.sampleRandom(rng))
			if feas && obj > rBest {
				rBest = obj
			}
		}
		randMean += rBest
	}
	randMean /= 5.0
	if best.Objective < randMean {
		t.Fatalf("expected Eagle (%.2f) >= random mean (%.2f)", best.Objective, randMean)
	}
}

func TestMultiObjectiveChebyshevScalarizer(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	sLat := Scalarizer{Mode: "chebyshev", Weights: []float64{0.8, 0.2}}
	sReg := Scalarizer{Mode: "chebyshev", Weights: []float64{0.2, 0.8}}

	candFastHighReg := []float64{10.0, 2.0}
	candSlowLowReg := []float64{2.0, 10.0}
	candBalanced := []float64{7.0, 7.0}

	if sLat.scalarObjective(candFastHighReg) <= sLat.scalarObjective(candSlowLowReg) {
		t.Fatal("latency-heavy scalarizer should prefer fast candidate")
	}
	if sReg.scalarObjective(candSlowLowReg) <= sReg.scalarObjective(candFastHighReg) {
		t.Fatal("register-heavy scalarizer should prefer low-reg candidate")
	}
	sBal := randomChebyshevScalarizer(rng, 2)
	if len(sBal.Weights) != 2 || math.Abs(sBal.Weights[0]+sBal.Weights[1]-1.0) > 1e-6 {
		t.Fatalf("expected normalized random simplex weights, got %v", sBal.Weights)
	}
	if sBal.scalarObjective(candBalanced) <= 0 {
		t.Fatal("expected positive scalar score for balanced candidate")
	}
}

func TestFunSearchIslandsClustersResetAndSimplicity(t *testing.T) {
	pop := NewPopulation(PopulationConfig{
		NumIslands:    4,
		ResetInterval: 100, // trigger manually below
		TempInit:      0.5,
		TempPeriod:    10,
		SigQuantStep:  0.5,
		Seed:          21,
	})

	// Same cluster signature on island 0: short vs verbose implementation.
	pop.Record(Node{ID: "verbose", Island: 0, Code: strings.Repeat("x", 400), Objective: 10.0, CaseSpeedups: map[int]float64{1: 10.0}, Valid: true})
	pop.Record(Node{ID: "concise", Island: 0, Code: "fast()", Objective: 10.0, CaseSpeedups: map[int]float64{1: 10.0}, Valid: true})

	conciseHits := 0
	for i := 0; i < 200; i++ {
		batch := pop.samplePromptBatch(0, 1)
		if len(batch) == 1 && batch[0].ID == "concise" {
			conciseHits++
		}
	}
	if conciseHits < 120 {
		t.Fatalf("expected simplicity bias to favor concise program (>120/200), got %d", conciseHits)
	}

	// Verify annealing schedule decreases temperature within a period.
	t0 := pop.IslandTemperature(0)
	pop.Record(Node{ID: "p2", Island: 0, Code: "a", Objective: 15.0, CaseSpeedups: map[int]float64{1: 15.0}, Valid: true})
	t1 := pop.IslandTemperature(0)
	if t1 >= t0 {
		t.Fatalf("expected cyclic temperature to anneal downward (t0=%.4f, t1=%.4f)", t0, t1)
	}

	// Sample with a moderate temperature so both clusters are drawn into the prompt batch.
	promptPop := NewPopulation(PopulationConfig{
		NumIslands:   2,
		TempInit:     5.0,
		TempPeriod:   10,
		SigQuantStep: 0.5,
		Seed:         21,
	})
	promptPop.Record(Node{ID: "v0", Island: 0, Code: "base()", Objective: 10.0, CaseSpeedups: map[int]float64{1: 10.0}, Valid: true})
	promptPop.Record(Node{ID: "v1", Island: 0, Code: "fast()", Objective: 15.0, CaseSpeedups: map[int]float64{1: 15.0}, Valid: true})
	prompt := formatProgressivePrompt(promptPop.samplePromptBatch(0, 2))
	if !strings.Contains(prompt, "variant_v0") || !strings.Contains(prompt, "Improved version of variant_v0") {
		t.Fatalf("unexpected progressive prompt:\n%s", prompt)
	}

	// ResetWeakIslands must reseed weak islands (1,2,3) from winning half.
	pop.Record(Node{ID: "isl2-win", Island: 2, Code: "win2()", Objective: 30.0, CaseSpeedups: map[int]float64{1: 30.0}, Valid: true})
	pop.Record(Node{ID: "isl3-win", Island: 3, Code: "win3()", Objective: 25.0, CaseSpeedups: map[int]float64{1: 25.0}, Valid: true})
	pop.Record(Node{ID: "isl1-weak", Island: 1, Code: "w1()", Objective: 1.0, CaseSpeedups: map[int]float64{1: 1.0}, Valid: true})
	reseeded := pop.ResetWeakIslands()
	if reseeded == 0 || pop.ResetsCount() != 1 {
		t.Fatalf("expected weak islands reseeded, got reseeded=%d resets=%d", reseeded, pop.ResetsCount())
	}
	if pop.islands[1].bestScore < 25.0 {
		t.Fatalf("expected weak island 1 reseeded from elite (>=25.0), got %.2f", pop.islands[1].bestScore)
	}
}

func TestMaxKernelBeamGateResumeCascadeAndStore(t *testing.T) {
	ctx := context.Background()
	pop := NewPopulation(PopulationConfig{
		NumIslands:          2,
		KeepFactor:          1.0,
		EnforceBeamGate:     true,
		BeamWidth:           2,
		CascadePlateauTurns: 3,
		Seed:                5,
	})

	if ok, _ := pop.Record(Node{ID: "root", Island: 0, Code: "base", Objective: 10.0, Valid: true}); !ok {
		t.Fatal("expected root accepted")
	}
	if ok, reason := pop.Record(Node{ID: "bad-child", ParentID: "root", Island: 0, Strategy: "vec2", Code: "slow", Objective: 9.0, Valid: true}); ok || !strings.Contains(reason, "regression gate") {
		t.Fatalf("expected parent regression gate rejection, got ok=%v reason=%q", ok, reason)
	}
	if ok, _ := pop.Record(Node{ID: "good-child", ParentID: "root", Island: 0, Strategy: "vec4", Code: "fast", Objective: 18.0, Valid: true, Timing: PhaseTiming{LLMMs: 500, BenchMs: 120}}); !ok {
		t.Fatal("expected good-child accepted")
	}

	// Beam branch assignment must skip already tried (root, vec2) and (root, vec4).
	tasks := pop.selectBeamBranches([]string{"vec2", "vec4", "swizzle", "splitkv"}, 1)
	for _, tk := range tasks {
		if tk.Parent.ID == "root" && (tk.Strategy == "vec2" || tk.Strategy == "vec4") {
			t.Fatalf("expected tried strategy %q skipped on root", tk.Strategy)
		}
	}

	// ResumeFromNode must find historical node including regressed ones.
	resumed, err := pop.resumeFromNode("bad-child")
	if err != nil || resumed.ID != "bad-child" {
		t.Fatalf("ResumeFromNode(bad-child): %v %+v", err, resumed)
	}

	// Dual-speed Cascade escalates after 3 plateau turns and resets on new best.
	pop.Record(Node{ID: "p1", ParentID: "good-child", Objective: 12.0, Valid: true})
	pop.Record(Node{ID: "p2", ParentID: "good-child", Objective: 12.0, Valid: true})
	pop.Record(Node{ID: "p3", ParentID: "good-child", Objective: 12.0, Valid: true})
	if pop.CascadeTier() != "strong" {
		t.Fatalf("expected CascadeTier=strong after 3 plateau turns, got %q (turns=%d)", pop.CascadeTier(), pop.PlateauTurns())
	}
	pop.Record(Node{ID: "breakthrough", ParentID: "good-child", Objective: 26.0, Valid: true})
	if pop.CascadeTier() != "fast" {
		t.Fatalf("expected CascadeTier=fast after new best, got %q", pop.CascadeTier())
	}

	// Round-trip through SQLite store.
	db, err := store.Open(filepath.Join(t.TempDir(), "pop.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	if err := db.EnsureCampaign(ctx, "c-evo", "Evo Campaign"); err != nil {
		t.Fatal(err)
	}
	for _, n := range pop.nodes {
		if err := pop.saveNodeToStore(ctx, db, "c-evo", *n); err != nil {
			t.Fatalf("SaveNodeToStore(%s): %v", n.ID, err)
		}
	}

	reloaded := NewPopulation(PopulationConfig{NumIslands: 2, BeamWidth: 2})
	if err := reloaded.LoadFromStore(ctx, db, "c-evo"); err != nil {
		t.Fatalf("LoadFromStore: %v", err)
	}
	if reloaded.Best() == nil || reloaded.Best().ID != "breakthrough" {
		t.Fatalf("expected reloaded best=breakthrough, got %+v", reloaded.Best())
	}
}
