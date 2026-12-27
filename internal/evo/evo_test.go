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

}

// randomDNA draws every active gene at random; it is the baseline that Eagle has to beat.
func randomDNA(specs []ParamSpec, rng *rand.Rand) DNA {
	dna := make(DNA)
	for _, sp := range specs {
		v := sampleSpecRandom(rng, sp)
		dna[sp.Name] = v
		if branch, ok := v.(string); ok && sp.Type == ParamOneOf {
			for k, bv := range randomDNA(sp.Branches[branch], rng) {
				dna[k] = bv
			}
		}
	}
	return dna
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
	if len(opt2.pool) == 0 {
		t.Fatal("expected non-empty restored firefly pool")
	}

	for i := 0; i < 35; i++ {
		tid, fid, dna := opt2.Suggest()
		obj, feas := syntheticKernelObjective(dna)
		opt2.Update(tid, fid, dna, obj, feas)
	}
	best := opt2.bestFly
	if best == nil || !best.Feasible {
		t.Fatalf("expected feasible best fly, got %+v", best)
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
			obj, feas := syntheticKernelObjective(randomDNA(space.Params, rng))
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

func TestIslandAnnealingAndReset(t *testing.T) {
	pop := NewPopulation(PopulationConfig{
		NumIslands:    4,
		ResetInterval: 100, // trigger manually below
		SigQuantStep:  0.5,
		Seed:          21,
	})

	// Same cluster signature on island 0: short vs verbose implementation.
	pop.Record(Node{ID: "verbose", Island: 0, Code: strings.Repeat("x", 400), Objective: 10.0, CaseSpeedups: map[int]float64{1: 10.0}, Valid: true})
	pop.Record(Node{ID: "concise", Island: 0, Code: "fast()", Objective: 10.0, CaseSpeedups: map[int]float64{1: 10.0}, Valid: true})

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

func TestRegressionGateCascadeAndStore(t *testing.T) {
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

	// Dual-speed Cascade escalates after 3 plateau turns and resets on new best.
	pop.Record(Node{ID: "p1", ParentID: "good-child", Objective: 12.0, Valid: true})
	pop.Record(Node{ID: "p2", ParentID: "good-child", Objective: 12.0, Valid: true})
	pop.Record(Node{ID: "p3", ParentID: "good-child", Objective: 12.0, Valid: true})
	if pop.CascadeTier() != "strong" {
		t.Fatalf("expected CascadeTier=strong after 3 plateau turns, got %q (turns=%d)", pop.CascadeTier(), pop.plateauTurns)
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
		if err := db.UpsertSearchNode(ctx, store.SearchNodeRecord{
			CampaignID: "c-evo", NodeID: n.ID, ParentID: n.ParentID, IslandID: n.Island, ClusterSig: n.ClusterSig,
			Strategy: n.Strategy, CodeLen: n.CodeLen, SpeedupPct: n.Objective, Valid: n.Valid, Regressed: n.Regressed, Seq: n.Seq,
		}); err != nil {
			t.Fatalf("UpsertSearchNode(%s): %v", n.ID, err)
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

func TestEagleLoadFromStoreSkipsIncompatibleSpace(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "x.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	mk := func(name string, vals ...string) *EagleOptimizer {
		o, err := NewEagleOptimizer(Space{Params: []ParamSpec{
			{Name: name, Type: ParamCategorical, Categories: vals},
			{Name: "W", Type: ParamCategorical, Categories: []string{"1", "2", "4"}},
		}}, EagleConfig{WarmupTrials: 4})
		if err != nil {
			t.Fatal(err)
		}
		return o
	}
	first := mk("BLOCK", "64", "128", "256")
	for i := 0; i < 6; i++ {
		id, p, d := first.Suggest()
		first.Update(id, p, d, float64(i), true)
	}
	if err := first.SaveToStore(ctx, db, "sweep:c1:root"); err != nil {
		t.Fatal(err)
	}
	second := mk("CHUNK", "7", "9", "11")
	if err := second.LoadFromStore(ctx, db, "sweep:c1:root"); err != nil {
		t.Fatal(err)
	}
	if len(second.pool) != 0 || second.bestFly != nil || second.nextTrial != 0 {
		t.Fatalf("incompatible space reused stale flies: pool=%d best=%+v nextTrial=%d", len(second.pool), second.bestFly, second.nextTrial)
	}
}
