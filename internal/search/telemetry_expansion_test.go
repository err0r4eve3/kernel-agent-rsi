package search

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestHasRealDeviceKernelIgnoresComments(t *testing.T) {
	commentOnly := "# Optimize Model.forward with @triton.jit on AMD RX 7900 XTX\nimport torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return x\n"
	if hasRealDeviceKernel(commentOnly) {
		t.Fatal("comment-only @triton.jit must not count as a real device kernel")
	}
	if !isPurePyTorchControl(".py", commentOnly) {
		t.Fatal("comment-only PyTorch module must be detected as pure PyTorch control")
	}

	realTriton := "import torch\nimport triton\n@triton.jit\ndef k(x): pass\n"
	if !hasRealDeviceKernel(realTriton) {
		t.Fatal("real @triton.jit must be detected as a device kernel")
	}
	if isPurePyTorchControl(".py", realTriton) {
		t.Fatal("Triton module must not be detected as pure PyTorch control")
	}

	realCUDA := "__global__ void k(float* x) {}\n"
	if !hasRealDeviceKernel(realCUDA) {
		t.Fatal("__global__ must be detected as a device kernel")
	}
	if isPurePyTorchControl(".cu", realCUDA) {
		t.Fatal(".cu file must not be detected as pure PyTorch control")
	}
}

func TestTelemetryAggregationForReasoningAndTruncations(t *testing.T) {
	r := &optimizeRun{}
	r.recordPromptTokens(ProposalResponse{
		InputTokens:        1000,
		CachedPromptTokens: 800,
		OutputTokens:       400,
		ReasoningTokens:    300,
		FinishReason:       "length",
		RetriedNoThinking:  true,
		TotalMs:            2500,
	})
	r.recordPlanTokens(ExecutionPlan{
		InputTokens:        500,
		CachedPromptTokens: 200,
		OutputTokens:       100,
		ReasoningTokens:    50,
		FinishReason:       "stop",
		TotalMs:            500,
	})
	r.arch = NewArchive(StrategyHillClimb, 2, 1, 0)
	r.fillTelemetry()
	tel := r.sum.Telemetry
	if tel.TotalReasoningTokens != 350 {
		t.Fatalf("TotalReasoningTokens=%d, want 350", tel.TotalReasoningTokens)
	}
	if tel.ReasoningTokenPct != 70.0 {
		t.Fatalf("ReasoningTokenPct=%.2f, want 70.0", tel.ReasoningTokenPct)
	}
	if tel.LengthTruncations != 1 {
		t.Fatalf("LengthTruncations=%d, want 1", tel.LengthTruncations)
	}
	if tel.ThinkingStarvationRetries != 1 {
		t.Fatalf("ThinkingStarvationRetries=%d, want 1", tel.ThinkingStarvationRetries)
	}
	if tel.BestHasDeviceKernel {
		t.Fatal("empty archive must report BestHasDeviceKernel=false")
	}
}

func TestPurePyTorchControlBootstrapPrefixLength(t *testing.T) {
	if len(strings.TrimSpace(purePyTorchBootstrapHint)) > 300 {
		t.Fatalf("bootstrap hint too long: %d bytes", len(purePyTorchBootstrapHint))
	}
	// Regression: BuildImmutablePrefix fills up to 2400 bytes when profile + KB are present;
	// Kernel Bootstrap must still be appended rather than silently dropped.
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.py")
	src := "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return x\n"
	if err := os.WriteFile(ctrl, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	longProfile := strings.Repeat("case 1: median 120.0us warm, 100 GB/s (10% of 960 GB/s peak)\n", 40)
	r, err := newOptimizeRun(context.Background(), OptimizeConfig{
		ControlPath:    ctrl,
		Cases:          []int{1},
		OutputDir:      filepath.Join(tmp, "out"),
		ProfileSummary: longProfile,
		Proposer:       &MockProposer{},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(r.staticPrefix, "## Kernel Bootstrap") {
		t.Fatalf("expected Kernel Bootstrap hint even with full 2400-byte immutable prefix (len=%d)", len(r.staticPrefix))
	}
}

func TestSelectProfileCasesCoversSmallAndLargeOrSlowest(t *testing.T) {
	if got := selectProfileCases(nil, nil); got != nil {
		t.Fatalf("empty cases: got %v", got)
	}
	if got := selectProfileCases([]int{3}, nil); !reflect.DeepEqual(got, []int{3}) {
		t.Fatalf("single case: got %v", got)
	}
	if got := selectProfileCases([]int{1, 5, 10, 19}, nil); !reflect.DeepEqual(got, []int{1, 19}) {
		t.Fatalf("baseline cases: got %v, want [1 19]", got)
	}
	if got := selectProfileCases([]int{1, 5, 10, 19}, map[int]float64{1: 20, 5: 30, 10: 99, 19: 50}); !reflect.DeepEqual(got, []int{1, 10}) {
		t.Fatalf("slowest candidate case: got %v, want [1 10]", got)
	}
	if got := selectProfileCases([]int{1, 5, 10, 19}, map[int]float64{1: 120, 5: 30, 10: 40, 19: 50}); !reflect.DeepEqual(got, []int{1, 19}) {
		t.Fatalf("when first is slowest, pair with last: got %v, want [1 19]", got)
	}
}

func TestWallBudgetStopsGracefullyAndConfirmsChampion(t *testing.T) {
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0}`), 0o644)
	r, err := newOptimizeRun(context.Background(), OptimizeConfig{
		ControlPath:   ctrl,
		Cases:         []int{1},
		Budget:        10,
		WallBudgetSec: 1,
		OutputDir:     filepath.Join(tmp, "out"),
		Proposer:      &MockProposer{},
	})
	if err != nil {
		t.Fatal(err)
	}
	r.runStart = time.Now().Add(-2 * time.Second)
	if !r.wallBudgetReached() {
		t.Fatal("expected wallBudgetReached() to return true after elapsed > WallBudgetSec")
	}
	runErr := r.runSequential(context.Background())
	if runErr != errWallBudgetReached {
		t.Fatalf("expected errWallBudgetReached, got %v", runErr)
	}
	if finErr := r.finish(context.Background(), runErr); finErr != nil {
		t.Fatalf("expected graceful nil error from finish on wall budget, got %v", finErr)
	}
	if r.sum.StopReason != "wall_budget_reached" {
		t.Fatalf("expected StopReason=wall_budget_reached, got %q", r.sum.StopReason)
	}
}

func TestLengthTruncationsPreservedAcrossRetry(t *testing.T) {
	r := &optimizeRun{}
	r.recordPromptTokens(ProposalResponse{
		InputTokens:       500,
		OutputTokens:      200,
		FinishReason:      "stop",
		RetriedNoThinking: true,
		LengthTruncations: 1,
	})
	r.recordPlanTokens(ExecutionPlan{
		InputTokens:       300,
		OutputTokens:      100,
		FinishReason:      "length",
		LengthTruncations: 0,
	})
	r.arch = NewArchive(StrategyHillClimb, 2, 1, 0)
	r.fillTelemetry()
	if r.sum.Telemetry.LengthTruncations != 2 {
		t.Fatalf("LengthTruncations=%d, want 2", r.sum.Telemetry.LengthTruncations)
	}
	if r.sum.Telemetry.ThinkingStarvationRetries != 1 {
		t.Fatalf("ThinkingStarvationRetries=%d, want 1", r.sum.Telemetry.ThinkingStarvationRetries)
	}
}

func TestDeriveControlKBQueryMatchesOperatorCards(t *testing.T) {
	q := deriveControlKBQuery("/tmp/fused_add_rms_norm.py", "import triton\nclass Model:\n  def forward(self, x, residual, weight): pass\n", "case 19: 500 GB/s")
	for _, want := range []string{"fused add rms norm", "rms_norm", "residual", "triton"} {
		if !strings.Contains(strings.ToLower(q), want) {
			t.Fatalf("query %q missing %q", q, want)
		}
	}
}
