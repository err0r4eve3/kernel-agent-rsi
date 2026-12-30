package verify

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPolicyWithControlContextBlocksCrossStrideAndOutputRankInT0(t *testing.T) {
	dir := t.TempDir()
	defnJSON := `{
  "name": "gqa_test_op",
  "axes": {
    "M": {"type": "var"},
    "D": {"type": "const", "value": 64}
  },
  "inputs": {
    "k": {"shape": ["M", "D"], "dtype": "bfloat16"},
    "v": {"shape": ["M", "D"], "dtype": "bfloat16"}
  },
  "outputs": {
    "out": {"shape": ["M", "D"], "dtype": "bfloat16"}
  },
  "reference": "def run(k, v):\n    return k + v\n"
}`
	if err := os.WriteFile(filepath.Join(dir, "definition.json"), []byte(defnJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	ctrlSrc := "import torch\ndef run(k, v):\n    return k + v\n"
	ctrlPath := filepath.Join(dir, "control.py")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	pol := PolicyWithControlContext(nil, ctrlPath, []byte(ctrlSrc))
	if pol == nil || pol.OperatorDefinitionJSON == "" || pol.DestinationPassingStyle {
		t.Fatalf("expected auto-discovered non-DPS FlashInfer definition, got %+v", pol)
	}

	c, err := NewClient("")
	if err != nil {
		t.Skipf("karsi-verify binary unavailable: %v", err)
	}
	defer c.Close()

	// Candidate mixes k.stride(0) into v_ptr load AND returns wrong rank (3D instead of 2D).
	badCand := `import torch
import triton
import triton.language as tl

@triton.jit
def _mix_k(k_ptr, v_ptr, out_ptr, ks0, M, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    kv = tl.load(k_ptr + pid * ks0 + offs)
    vv = tl.load(v_ptr + pid * ks0 + offs)
    tl.store(out_ptr + pid * 64 + offs, kv + vv)

def run(k, v):
    M = k.shape[0]
    out = torch.empty((M, 64), device=k.device, dtype=k.dtype)
    _mix_k[(M,)](k, v, out, k.stride(0), M, BLOCK_D=64)
    return out.unsqueeze(0)
`
	rep, err := c.LintKernel(badCand, pol)
	if err != nil {
		t.Fatalf("LintKernel failed: %v", err)
	}
	if rep.Passed || rep.ErrorCount < 2 {
		t.Fatalf("expected strict T0 rejection with >=2 errors (KP41 + KP43), got %+v", rep)
	}
	var sawKP41, sawKP43 bool
	for _, d := range rep.Diagnostics {
		if d.RuleID == "KP41" && strings.EqualFold(d.Severity, "error") {
			sawKP41 = true
		}
		if d.RuleID == "KP43" && strings.EqualFold(d.Severity, "error") {
			sawKP43 = true
		}
	}
	if !sawKP41 || !sawKP43 {
		t.Fatalf("expected KP41 and KP43 Error diagnostics, got %+v", rep.Diagnostics)
	}

	// Clean strided candidate passes with 0 errors.
	goodCand := `import torch
import triton
import triton.language as tl

@triton.jit
def _ok_k(k_ptr, v_ptr, out_ptr, ks0, vs0, M, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    kv = tl.load(k_ptr + pid * ks0 + offs)
    vv = tl.load(v_ptr + pid * vs0 + offs)
    tl.store(out_ptr + pid * 64 + offs, kv + vv)

def run(k, v):
    M = k.shape[0]
    out = torch.empty((M, 64), device=k.device, dtype=k.dtype)
    _ok_k[(M,)](k, v, out, k.stride(0), v.stride(0), M, BLOCK_D=64)
    return out
`
	okRep, err := c.LintKernel(goodCand, pol)
	if err != nil {
		t.Fatalf("LintKernel clean failed: %v", err)
	}
	if !okRep.Passed || okRep.ErrorCount != 0 {
		t.Fatalf("expected clean candidate to pass strict T0, got %+v", okRep)
	}
}
