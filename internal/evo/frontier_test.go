package evo

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

func TestNoveltyGateRejectsNearDuplicate(t *testing.T) {
	gate := NoveltyGate{K: 4, MaxSimilarity: 0.90}
	base := `__global__ void k(float* out, int n) { int i = threadIdx.x; if (i < n) out[i] = out[i] * 2.0f; }`
	commentOnly := `// tweaked comment
__global__ void k(float* out, int n) { int i = threadIdx.x; if (i < n) out[i] = out[i] * 2.0f; }`
	novel, sim, idx := gate.Check(commentOnly, []string{base})
	if novel || idx != 0 || sim < 0.99 {
		t.Fatalf("expected comment-only duplicate rejected, got novel=%v sim=%v idx=%d", novel, sim, idx)
	}

	diff := `__global__ void split_kv(float* q, float* k, float* v, float* o) { __shared__ float sm[32]; sm[threadIdx.x] = k[threadIdx.x]; __syncthreads(); o[threadIdx.x] = sm[0] + v[threadIdx.x]; }`
	novel2, _, _ := gate.Check(diff, []string{base})
	if !novel2 {
		t.Fatalf("expected structurally different kernel accepted")
	}
}

func TestBehaviorGridAndParetoFront(t *testing.T) {
	grid := NewBehaviorGrid()
	n1 := &Node{ID: "low-lds", Objective: 10, Valid: true, CaseSpeedups: map[int]float64{0: 1.5, 1: 1.0}}
	n2 := &Node{ID: "low-lds-better", Objective: 20, Valid: true, CaseSpeedups: map[int]float64{0: 2.0, 1: 1.1}}
	n3 := &Node{ID: "high-lds-spec", Objective: 15, Valid: true, CaseSpeedups: map[int]float64{0: 1.0, 1: 2.4}}

	cLow := BucketizeBehavior(60, 24*1024, "direct_frag")
	cHigh := BucketizeBehavior(128, 48*1024, "split_kv")
	if !grid.Insert(n1, cLow) || !grid.Insert(n2, cLow) || !grid.Insert(n3, cHigh) {
		t.Fatalf("expected inserts to succeed")
	}
	elites := grid.Elites()
	if len(elites) != 2 || elites[0].ID != "low-lds-better" || elites[1].ID != "high-lds-spec" {
		t.Fatalf("unexpected behavior elites: %+v", elites)
	}

	front, perCase := ParetoFrontByCase([]*Node{n1, n2, n3})
	if len(front) != 2 || perCase[0].ID != "low-lds-better" || perCase[1].ID != "high-lds-spec" {
		t.Fatalf("unexpected Pareto front: front=%+v perCase=%+v", front, perCase)
	}
}

func TestEntropicUtilityPoliciesAndBandit(t *testing.T) {
	rewards := []float64{1.0, 1.0, 1.0, 4.0}
	uLow := EntropicUtility(rewards, 0.0)
	uHigh := EntropicUtility(rewards, 2.0)
	if math.Abs(uLow-1.75) > 1e-6 || uHigh <= uLow {
		t.Fatalf("expected high beta to favor tail breakthrough: uLow=%v uHigh=%v", uLow, uHigh)
	}

	nSteady := &Node{ID: "steady", Depth: 1, Visits: 1, Objective: 1.5, Valid: true, CaseSpeedups: map[int]float64{0: 1.5, 1: 1.5}}
	nTail := &Node{ID: "tail", Depth: 4, Visits: 1, Objective: 1.4, Valid: true, CaseSpeedups: map[int]float64{0: 0.9, 1: 3.2}}
	rng := rand.New(rand.NewSource(7))
	if picked := (EntropicPUCTPolicy{Beta: 2.0, CPUCT: 0.1}).SelectParent([]*Node{nSteady, nTail}, rng); picked == nil || picked.ID != "tail" {
		t.Fatalf("expected EntropicPUCT to select tail breakthrough, got %+v", picked)
	}
	if picked := (DeepSweepPolicy{}).SelectParent([]*Node{nSteady, nTail}, rng); picked == nil || picked.ID != "tail" {
		t.Fatalf("expected DeepSweep to select deepest node, got %+v", picked)
	}

	bandit := NewEnsembleBandit([]string{"fast", "strong"}, 1.0)
	var wg sync.WaitGroup
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if i%2 == 0 {
				bandit.Record("fast", 0.2)
			} else {
				bandit.Record("strong", 1.5)
			}
		}(i)
	}
	wg.Wait()
	if got := bandit.Select(); got != "strong" {
		t.Fatalf("expected bandit to prefer stronger arm, got %q", got)
	}
}
