package search

import (
	"reflect"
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
