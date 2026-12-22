package search

import (
	"strings"
	"testing"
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
	const hint = "\n\n## Kernel Bootstrap\n- Baseline is pure PyTorch eager (no custom GPU kernel yet): replace Model.forward with a fused @triton.jit kernel early (preserving class Model signature and return format), then tune tiling, split-KV/parallelism, memory coalescing, and num_warps."
	if len(strings.TrimSpace(hint)) > 300 {
		t.Fatalf("bootstrap hint too long: %d bytes", len(hint))
	}
}
