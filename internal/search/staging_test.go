package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestArchiveStagingLifecycle(t *testing.T) {
	a := NewArchive(StrategyMAPElites, 2, 2, 4)
	a.Record(Candidate{ID: "root", SourcePath: "r", SpeedupPct: 0, Valid: true}, "src0")
	a.Record(Candidate{ID: "c1", ParentID: "root", SourcePath: "c1", SpeedupPct: -4.0, Verdict: "REGRESSION", Valid: false}, "src1")

	if !a.StageCandidate("c1", 2, "REGRESSION", true) {
		t.Fatalf("expected StageCandidate to succeed")
	}
	if p := a.PeekActiveStaged(); p == nil || p.ID != "c1" || p.StagingRemaining != 2 {
		t.Fatalf("unexpected PeekActiveStaged: %+v", p)
	}
	if p := a.PopActiveStaged(); p == nil || p.ID != "c1" || p.StagingRemaining != 1 {
		t.Fatalf("unexpected first PopActiveStaged: %+v", p)
	}
	if !a.PromoteStagedParent("c1") {
		t.Fatalf("expected PromoteStagedParent to return true")
	}
	if p := a.PeekActiveStaged(); p != nil {
		t.Fatalf("expected no active staged after promotion, got %+v", p)
	}

	// Expiry test.
	a.Record(Candidate{ID: "c2", ParentID: "root", SourcePath: "c2", SpeedupPct: -2.0, Verdict: "REGRESSION", Valid: false}, "src2")
	a.StageCandidate("c2", 1, "REGRESSION", false)
	_ = a.PopActiveStaged()
	if pruned := a.PruneExpiredStaged(); pruned != 1 {
		t.Fatalf("expected 1 pruned expired candidate, got %d", pruned)
	}
	if p := a.PeekActiveStaged(); p != nil {
		t.Fatalf("expected nil after prune, got %+v", p)
	}
}

type fakePlanFunc struct {
	plan ExecutionPlan
	used bool
}

func (f *fakePlanFunc) Plan(_ context.Context, _ ProposalRequest, _ int, _ string, _ []string) (ExecutionPlan, error) {
	if f.used {
		return ExecutionPlan{Goal: "done", Steps: []PlanStep{{StepID: "s_extra", Hypothesis: "noop", Instruction: "noop"}}}, nil
	}
	f.used = true
	return f.plan, nil
}

type seqProposer struct {
	steps []func(req ProposalRequest) ProposalResponse
	idx   int
}

func (s *seqProposer) Propose(_ context.Context, req ProposalRequest) (ProposalResponse, error) {
	if s.idx >= len(s.steps) {
		return ProposalResponse{Family: "fallback", Hypothesis: "done"}, nil
	}
	fn := s.steps[s.idx]
	s.idx++
	return fn(req), nil
}

func TestOptimizeNonMonotonicStagingPromotion(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	cli := buildCLIForSearch(t)
	tmp := t.TempDir()
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	ctrl := filepath.Join(tmp, "ctrl.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0, "jitter_pct": 0.2, "correct": true}`), 0o644)

	var seenParents []string
	planner := &fakePlanFunc{
		plan: ExecutionPlan{
			Goal: "two-step structural refactor",
			Steps: []PlanStep{
				{StepID: "s1", Family: "lds_layout", Hypothesis: "step1 lower LDS", Instruction: "refactor layout", StagingTTL: 1},
				{StepID: "s2", Family: "reuse_r2", Hypothesis: "step2 add R=2", Instruction: "add R=2 reuse"},
			},
		},
	}
	prop := &seqProposer{
		steps: []func(req ProposalRequest) ProposalResponse{
			func(req ProposalRequest) ProposalResponse {
				seenParents = append(seenParents, req.ParentID)
				// Slight regression (-4% latency -> 52 us) but numerically correct -> should be staged!
				return ProposalResponse{
					Family:          "lds_layout",
					Hypothesis:      "step1 lower LDS",
					CandidateSource: `{"latency_us": 52.0, "jitter_pct": 0.2, "correct": true}`,
				}
			},
			func(req ProposalRequest) ProposalResponse {
				seenParents = append(seenParents, req.ParentID)
				// Second step completes refactor on top of staged parent -> strong GAIN (40 us).
				return ProposalResponse{
					Family:          "reuse_r2",
					Hypothesis:      "step2 add R=2",
					CandidateSource: `{"latency_us": 40.0, "jitter_pct": 0.2, "correct": true}`,
				}
			},
		},
	}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:             ctrl,
		Cases:                   []int{1},
		Budget:                  2,
		SkipT0:                  true,
		DisableEarlyStop:        true,
		MaxRepairAttempts:       0,
		MaxStagingRegressionPct: 10.0,
		OrchestratorMode:        "plan-execute",
		Planner:                 planner,
		PlanHorizon:             2,
		ReplanAfterFailures:     1, // would abort plan if step1 were NOT staged!
		Proposer:                prop,
		Adapter:                 &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:                c,
		MemoryStore:             st,
		OutputDir:               filepath.Join(tmp, "out"),
		PairedProcs:             3,
		PairedSamples:           5,
	})
	if err != nil {
		t.Fatalf("Optimize failed: %v", err)
	}
	if sum.Telemetry.StagedCandidates < 1 {
		t.Fatalf("expected >=1 staged candidate, got %+v", sum.Telemetry)
	}
	if sum.Telemetry.StagedPromotions < 1 {
		t.Fatalf("expected >=1 staged promotion, got %+v", sum.Telemetry)
	}
	if len(seenParents) < 2 || !strings.HasPrefix(seenParents[1], "it00") {
		t.Fatalf("expected step2 to build on staged step1 parent (it00*), got parents=%v", seenParents)
	}
	if sum.Best == nil || sum.Best.SpeedupPct <= 0 {
		t.Fatalf("expected positive best gain after staging promotion, got %+v", sum.Best)
	}
}

func TestOptimizeLockAndAntiTrivialRejectsBeforeGPU(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	cli := buildCLIForSearch(t)
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.cu")
	ctrlSrc := `// immutable header
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  if (i < n) b[i] = a[i] * 2.0f;
  // KARSI-EVOLVE-END
}
`
	_ = os.WriteFile(ctrl, []byte(ctrlSrc), 0o644)

	badOutside := `// tampered header
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  if (i < n) b[i] = a[i] * 2.0f;
  // KARSI-EVOLVE-END
}
`
	commentOnly := `// immutable header
__global__ void k(const float* a, float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // KARSI-EVOLVE-BEGIN
  // fake opt comment
  if (i < n) b[i] = a[i] * 2.0f;
  // KARSI-EVOLVE-END
}
`
	prop := &seqProposer{
		steps: []func(req ProposalRequest) ProposalResponse{
			func(_ ProposalRequest) ProposalResponse {
				return ProposalResponse{Family: "bad", Hypothesis: "tamper header", CandidateSource: badOutside}
			},
			func(_ ProposalRequest) ProposalResponse {
				return ProposalResponse{Family: "noop", Hypothesis: "comment only", CandidateSource: commentOnly}
			},
		},
	}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:          ctrl,
		Cases:                []int{1},
		Budget:               2,
		MaxRepairAttempts:    0,
		LockKernelSignatures: true,
		OrchestratorMode:     "sequential",
		Proposer:             prop,
		Adapter:              &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:             c,
		OutputDir:            filepath.Join(tmp, "out"),
		PairedProcs:          2,
		PairedSamples:        3,
	})
	if err != nil {
		t.Fatalf("Optimize failed: %v", err)
	}
	if sum.Telemetry.LockRejects < 1 {
		t.Fatalf("expected LockRejects >= 1, got %+v", sum.Telemetry)
	}
	if sum.Telemetry.TrivialNoopRejects < 1 {
		t.Fatalf("expected TrivialNoopRejects >= 1, got %+v", sum.Telemetry)
	}
}
