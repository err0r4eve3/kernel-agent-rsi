package session

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestBuildWorkerSessionSnapshotFirstTurnModeAndJudgeContract(t *testing.T) {
	t.Parallel()

	pyOnly := "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return torch.softmax(x, dim=-1)\n"
	tritonParent := "import torch\nimport triton\nimport triton.language as tl\n@triton.jit\ndef _k(x):\n    pass\n"

	// 1. Parent without a device kernel: full device kernel design on Turn 1 + Judge Contract rendered.
	stPy := search.CampaignNextView{
		Campaign: "c-py",
		Parent:   search.CampaignParent{ID: "root", Source: pyOnly},
		JudgeContract: []string{
			"outputs: out0 bfloat16[4 128] (case 1)",
			"tolerances: bfloat16: atol=0.01, rtol=0.01 + fp64 certified interval",
			"adversarial checks: query_A_and_B, strided_nan_gap",
			"precision probe (runtime matmul operands): single_bf16=fail; dual_bf16=pass",
		},
	}
	snapPy, _ := BuildWorkerSessionSnapshot("", stPy, "kernel.py", 1, 1, nil, "")
	if !strings.Contains(snapPy, "parent has no device kernel") || !strings.Contains(snapPy, "complete GPU device kernel") {
		t.Fatalf("expected full device kernel Turn-1 instruction for PyTorch parent:\n%s", snapPy)
	}
	if !strings.Contains(snapPy, "Judge Contract (measured by evaluator):") || !strings.Contains(snapPy, "dual_bf16=pass") {
		t.Fatalf("expected Judge Contract section in snapshot:\n%s", snapPy)
	}

	// 2. Parent with a device kernel and no judge_contract: keeps minimal edit instruction & omits Judge Contract.
	stTriton := search.CampaignNextView{
		Campaign: "c-triton",
		Parent:   search.CampaignParent{ID: "root", Source: tritonParent},
	}
	snapTr, _ := BuildWorkerSessionSnapshot("", stTriton, "kernel.py", 1, 1, nil, "")
	if !strings.Contains(snapTr, "parent already has a device kernel") || !strings.Contains(snapTr, "smallest edit") {
		t.Fatalf("expected minimal-edit Turn-1 instruction for Triton parent:\n%s", snapTr)
	}
	if strings.Contains(snapTr, "Judge Contract") {
		t.Fatalf("expected Judge Contract section omitted when adapter provides none:\n%s", snapTr)
	}
}
