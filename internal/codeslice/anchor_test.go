package codeslice

import (
	"os"
	"path/filepath"
	"testing"
)

func TestGroundHotspotsPythonTritonAndHostGlue(t *testing.T) {
	dir := t.TempDir()
	src := `import torch
import triton
import triton.language as tl

@triton.autotune(configs=[triton.Config({"BLOCK_M": 64}, num_warps=8)], key=["N"])
@triton.jit
def my_kernel(X, Y, N, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.load(X + pid * BLOCK_M + tl.arange(0, BLOCK_M))
    acc = tl.dot(x, x)
    tl.store(Y + pid, acc)

def run_op(x):
    xc = x.contiguous()
    y = torch.empty_like(xc)
    my_kernel[(1,)](xc, y, x.numel())
    return y
`
	p := filepath.Join(dir, "cand.py")
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}

	spans, err := GroundHotspots(p, "memory_bandwidth_bound", "implicit_glue: 66.2% (via aten::contiguous); n_spills=24; l2_hit_pct=35", 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) < 2 {
		t.Fatalf("expected >=2 grounded spans, got %+v", spans)
	}
	var sawGlue, sawSpill, sawL2 bool
	for _, sp := range spans {
		switch sp.Target {
		case "implicit_glue":
			sawGlue = true
			if sp.StartLine > 14 || sp.EndLine < 14 {
				t.Fatalf("implicit_glue span %d-%d does not cover line 14 (.contiguous)", sp.StartLine, sp.EndLine)
			}
			if sp.Symbol != "run_op" {
				t.Fatalf("expected host symbol run_op, got %q", sp.Symbol)
			}
		case "register_spill_or_occupancy":
			sawSpill = true
		case "l2_swizzle_or_gmem_load":
			sawL2 = true
		}
	}
	if !sawGlue || !sawSpill || !sawL2 {
		t.Fatalf("expected glue+spill+l2 spans, got %+v", spans)
	}
}

func TestGroundHotspotsSkipsProtectedAndFallbackEntry(t *testing.T) {
	dir := t.TempDir()
	src := `// KARSI-PROTECTED-BEGIN
__global__ void helper_load(float* x) {
    int tid = blockIdx.x;
}
// KARSI-PROTECTED-END

__global__ void main_kernel(float* x, float* y) {
    int i = threadIdx.x;
    y[i] = x[i] * 2.0f;
}
`
	p := filepath.Join(dir, "cand.cu")
	if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	spans, err := GroundHotspots(p, "dram_wait", "long_scoreboard", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 1 {
		t.Fatalf("expected 1 fallback span skipping protected helper, got %+v", spans)
	}
	if spans[0].Symbol != "main_kernel" || spans[0].Target != "kernel_entry" {
		t.Fatalf("unexpected span: %+v", spans[0])
	}
}
