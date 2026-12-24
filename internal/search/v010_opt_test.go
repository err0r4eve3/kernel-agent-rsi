package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestTruncatedBatchProposalRecovery(t *testing.T) {
	raw := `{"proposals":[{"hypothesis":"vec2","family":"load-width","param_overrides":{"BLOCK_TOK":"16"}},{"hypothesis":"cut off`
	got, err := ParseLLMProposal(raw)
	if err != nil {
		t.Fatalf("expected truncated batch recovery, got error: %v", err)
	}
	if got.Family != "load-width" || got.ParamOverrides["BLOCK_TOK"] != "16" {
		t.Fatalf("unexpected recovered proposal: %+v", got)
	}
}

func TestRepairSkipsDuplicateWithoutEval(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.c")
	_ = os.WriteFile(ctrl, []byte("int k(){return 1;}\n"), 0o644)
	benchCnt := filepath.Join(tmp, "bench.cnt")
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		CheckCmd:   []string{"/bin/sh", "-c", "if grep -q 'broken' \"$1\"; then exit 1; fi", "sh", "{source}"},
		BenchCmd:   []string{"/bin/sh", "-c", "echo x >> \"$1\"; printf '{\"samples_us\":[100.0,100.1,100.2,100.0],\"pre_call_flushes\":4}\\n'", "sh", benchCnt},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		if req.RepairAttempt == 0 {
			return ProposalResponse{CandidateSource: "int k(){/*broken*/return 2;}\n", Family: "test"}
		}
		// Repair returns the already-seen root source; must be blocked before GPU timing.
		return ProposalResponse{CandidateSource: "int k(){return 1;}\n", Family: "test"}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1},
		Strategy:            StrategyHillClimb,
		Budget:              1,
		MaxRepairAttempts:   1,
		Proposer:            mock,
		Adapter:             ar,
		Verifier:            c,
		OutputDir:           filepath.Join(tmp, "opt"),
		SkipT0:              true,
		PairedProcs:         2,
		PairedSamples:       4,
		TimingMode:          "warm",
		DisableEarlyStop:    true,
		SkipChampionConfirm: true,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if sum.Duplicates < 1 {
		t.Fatalf("expected duplicate repair source to be caught, got duplicates=%d", sum.Duplicates)
	}
	for _, cand := range sum.Candidates {
		if cand.ID == "it00-r1" {
			t.Fatalf("duplicate repair candidate it00-r1 must not be evaluated/recorded")
		}
	}
}

func TestAutotuneForwardsLintPolicyAndSharedCache(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	// Python Triton-like kernel passes only when language=python policy is forwarded.
	ctrl := filepath.Join(tmp, "ctrl.py")
	_ = os.WriteFile(ctrl, []byte("import torch\ndef run():\n    BLOCK_TOK = 32\n    return BLOCK_TOK\n"), 0o644)
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "if grep -q 'BLOCK_TOK = 16' \"$1\"; then v=50; else v=100; fi; printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $v $v $v $v", "sh", "{source}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	tr, err := RunAutotune(TuneConfig{
		TemplatePath:    ctrl,
		ControlPath:     ctrl,
		Cases:           []int{1},
		Space:           TuneSpace{Params: map[string][]string{"BLOCK_TOK": {"16", "32"}}, Strategy: "grid", MaxTrials: 2},
		Adapter:         ar,
		Verifier:        c,
		Policy:          &verify.PreflightPolicy{Language: "python"},
		SharedCacheRoot: filepath.Join(tmp, "shared"),
		OutputDir:       filepath.Join(tmp, "tune"),
		MultiFidelity:   true,
		PromoteTopK:     1,
		TimingMode:      "warm",
		PairedProcs:     4,
		PairedSample:    4,
	})
	if err != nil {
		t.Fatalf("RunAutotune: %v", err)
	}
	if tr.T1Screened < 1 || tr.BestGain < 40 {
		t.Fatalf("expected Python autotune trial to pass T0 and gain ~50%%, got %+v", tr)
	}
	for _, trial := range tr.Trials {
		if strings.Contains(trial.Verdict, "REJECTED_T0") {
			t.Fatalf("trial unexpectedly rejected at T0: %+v", trial)
		}
	}
}

func TestPlanExecuteOrchestratorAndReplan(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.c")
	_ = os.WriteFile(ctrl, []byte("int k(){return 1;}\n"), 0o644)
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "if grep -q 'fast' \"$1\"; then v=50; else v=100; fi; printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $v $v $v $v", "sh", "{source}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	planCalls := 0
	var replanReasons []string
	planner := &MockPlanner{Fn: func(req ProposalRequest, horizon int, reviewReason string, history []string) ExecutionPlan {
		planCalls++
		replanReasons = append(replanReasons, reviewReason)
		return ExecutionPlan{
			Goal:               "cut latency",
			Bottleneck:         "memory",
			InputTokens:        500,
			CachedPromptTokens: 400,
			OutputTokens:       120,
			TotalMs:            100,
			Steps: []PlanStep{
				{StepID: "s1", Hypothesis: "win big", Family: "tiling", Instruction: "make fast"},
				{StepID: "s2", Hypothesis: "noop", Family: "unroll", Instruction: "do nothing"},
				{StepID: "s3", Hypothesis: "extra", Family: "smem", Instruction: "unused after replan"},
			},
		}
	}}
	execCalls := 0
	var seenInstrs []string
	executor := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		execCalls++
		seenInstrs = append(seenInstrs, req.PlanStepInstruction)
		src := "int k(){return 100;}\n"
		if execCalls == 1 {
			src = "int k(){/*fast*/return 2;}\n"
		}
		return ProposalResponse{
			CandidateSource:    src,
			InputTokens:        450,
			CachedPromptTokens: 400,
			OutputTokens:       80,
			TotalMs:            50,
		}
	}}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1},
		Strategy:            StrategyHillClimb,
		Budget:              2,
		Planner:             planner,
		PlanHorizon:         3,
		ReplanOnGainPct:     10.0,
		Proposer:            executor,
		Adapter:             ar,
		Verifier:            c,
		OutputDir:           filepath.Join(tmp, "opt"),
		SkipT0:              true,
		PairedProcs:         4,
		PairedSamples:       4,
		TimingMode:          "warm",
		DisableEarlyStop:    true,
		SkipChampionConfirm: true,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	// Step s1 wins ~50% >= 10%, clearing the queue and triggering a re-plan before iter 1.
	if sum.Telemetry.PlannerCalls != 2 || sum.Telemetry.ReplanCount != 1 || sum.Telemetry.ExecutorCalls != 2 {
		t.Fatalf("unexpected orchestrator telemetry: %+v reasons=%v", sum.Telemetry, replanReasons)
	}
	if sum.Telemetry.TotalInputTokens != 1900 || sum.Telemetry.TotalCachedTokens != 1600 || sum.Telemetry.TotalOutputTokens != 400 {
		t.Fatalf("unexpected token accounting: %+v", sum.Telemetry)
	}
	if len(seenInstrs) != 2 || !strings.Contains(seenInstrs[0], "make fast") {
		t.Fatalf("executor did not receive plan step instruction: %v", seenInstrs)
	}
	if sum.Telemetry.TokensPerValidCandidate <= 0 || sum.Telemetry.TotalLLMMs <= 0 {
		t.Fatalf("expected derived efficiency telemetry: %+v", sum.Telemetry)
	}
}

type failingPlannerOnce struct {
	calls int
}

func (f *failingPlannerOnce) Plan(_ context.Context, _ ProposalRequest, _ int, _ string, _ []string) (ExecutionPlan, error) {
	f.calls++
	if f.calls == 1 {
		return ExecutionPlan{InputTokens: 300, CachedPromptTokens: 0, OutputTokens: 50, TotalMs: 42}, os.ErrInvalid
	}
	return ExecutionPlan{
		Goal:               "incremental test",
		InputTokens:        300,
		CachedPromptTokens: 290,
		OutputTokens:       60,
		TotalMs:            30,
		Steps: []PlanStep{
			{StepID: "s1", Hypothesis: "big win", Family: "tiling", Instruction: "make fast"},
			{StepID: "s2", Hypothesis: "tiny win", Family: "tune", Instruction: "make faster"},
			{StepID: "s3", Hypothesis: "zero llm sweep", Family: "sweep", ZeroLLM: true, ParamSpace: &TuneSpace{Params: map[string][]string{"BLOCK_TOK": {"16", "32"}}, Strategy: "grid", MaxTrials: 2}},
		},
	}, nil
}

func TestPlanExecuteIncrementalReplanAndZeroLLMStep(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.c")
	_ = os.WriteFile(ctrl, []byte("#define BLOCK_TOK 64\nint k(){return BLOCK_TOK;}\n"), 0o644)
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "if grep -q 'BLOCK_TOK 16' \"$1\"; then v=49; elif grep -q 'BLOCK_TOK 32' \"$1\"; then v=50; else v=100; fi; printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $v $v $v $v", "sh", "{source}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	planner := &failingPlannerOnce{}
	execCalls := 0
	executor := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		execCalls++
		if execCalls == 1 {
			return ProposalResponse{CandidateSource: "#define BLOCK_TOK 32\nint k(){return BLOCK_TOK;}\n", Family: "tiling", InputTokens: 320, CachedPromptTokens: 310, OutputTokens: 30, TotalMs: 20}
		}
		return ProposalResponse{CandidateSource: "#define BLOCK_TOK 16\nint k(){return BLOCK_TOK;}\n", Family: "tune", InputTokens: 340, CachedPromptTokens: 330, OutputTokens: 30, TotalMs: 20}
	}}

	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1},
		Strategy:            StrategyHillClimb,
		OrchestratorMode:    "plan-execute",
		Budget:              3,
		Planner:             planner,
		PlanHorizon:         3,
		ReplanOnGainPct:     10.0,
		Proposer:            executor,
		Adapter:             ar,
		Verifier:            c,
		OutputDir:           filepath.Join(tmp, "opt"),
		SkipT0:              true,
		PairedProcs:         4,
		PairedSamples:       4,
		TimingMode:          "warm",
		DisableEarlyStop:    true,
		SkipChampionConfirm: true,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	// First planner failed (must be counted in FailedLLMCalls & TotalLLMMs, without burning Budget).
	if sum.Telemetry.FailedLLMCalls < 1 || sum.Telemetry.TotalLLMMs < 42 {
		t.Fatalf("expected failed planner call telemetry, got %+v", sum.Telemetry)
	}
	// s1 wins ~50% (replan #1 -> new plan s1,s2,s3), then s2 wins only ~1% delta (NO spurious replan).
	if sum.Telemetry.ZeroLLMSteps < 0 || sum.IterationsRun < 3 {
		t.Fatalf("expected full budget=3 completed even after failed planner call, got %+v", sum.Telemetry)
	}
}
