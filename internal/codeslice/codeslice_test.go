package codeslice

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMultiFileCUDACallGraphAndBlastRadius(t *testing.T) {
	sources := map[string]string{
		"helpers.cuh": `#ifndef HELPERS_CUH
#define HELPERS_CUH
#define BLOCK_M 128

__device__ __forceinline__ float warp_reduce(float x) {
    return x * 0.5f;
}
#endif
`,
		"kernel.cu": `#include "helpers.cuh"

__global__ void mla_kernel(const float *q, float *out, int n) {
    int idx = threadIdx.x;
    if (idx < n) {
        out[idx] = warp_reduce(q[idx]);
    }
}

void launch_mla(const float *q, float *out, int n) {
    mla_kernel<<<1, BLOCK_M>>>(q, out, n);
}
`,
		"harness.cu": `#include "kernel.cu"

// KARSI-PROTECTED-BEGIN
void run_bench(const float *q, float *out, int n) {
    launch_mla(q, out, n);
}
// KARSI-PROTECTED-END
`,
	}

	g, err := BuildFromSources("/repo", sources)
	if err != nil {
		t.Fatalf("BuildFromSources: %v", err)
	}

	out := g.Outline()
	if out.FileCount != 3 {
		t.Fatalf("expected 3 files, got %d", out.FileCount)
	}

	findSym := func(name string) Symbol {
		t.Helper()
		for _, s := range g.Symbols {
			if s.Name == name {
				return s
			}
		}
		t.Fatalf("symbol %q not found in %+v", name, g.Symbols)
		return Symbol{}
	}

	if got := findSym("BLOCK_M"); got.Kind != "macro" {
		t.Fatalf("expected BLOCK_M macro, got %+v", got)
	}
	if got := findSym("warp_reduce"); got.Kind != "device_fn" {
		t.Fatalf("expected warp_reduce device_fn, got %+v", got)
	}
	if got := findSym("mla_kernel"); got.Kind != "kernel" || got.Protected {
		t.Fatalf("expected mla_kernel kernel (unprotected), got %+v", got)
	}
	if got := findSym("run_bench"); !got.Protected {
		t.Fatalf("expected run_bench marked protected, got %+v", got)
	}

	// Verify include guard HELPERS_CUH was filtered out.
	for _, s := range g.Symbols {
		if s.Name == "HELPERS_CUH" {
			t.Fatalf("expected include guard HELPERS_CUH filtered out, got %+v", s)
		}
	}

	// Verify resolved #include edge.
	foundInc := false
	for _, e := range g.Includes {
		if e.FromFile == "kernel.cu" && e.ResolvedFile == "helpers.cuh" {
			foundInc = true
		}
	}
	if !foundInc {
		t.Fatalf("expected kernel.cu -> helpers.cuh include edge, got %+v", g.Includes)
	}

	sl := g.Slice(SliceOptions{Symbol: "mla_kernel", Depth: 2, MaxBytes: 4096})
	if sl.Bytes > 4096 || len(sl.Markdown) > 4096 {
		t.Fatalf("slice exceeded max bytes: %d", sl.Bytes)
	}
	if len(sl.Matched) != 1 || sl.Matched[0].ID != "kernel.cu:mla_kernel" {
		t.Fatalf("unexpected matched: %+v", sl.Matched)
	}

	blastIDs := make(map[string]bool)
	for _, b := range sl.BlastRadius {
		blastIDs[b.ID] = true
	}
	if !blastIDs["kernel.cu:launch_mla"] || !blastIDs["harness.cu:run_bench"] {
		t.Fatalf("expected launch_mla and run_bench in BlastRadius, got %+v", sl.BlastRadius)
	}

	calleeIDs := make(map[string]bool)
	for _, c := range sl.Callees {
		calleeIDs[c.ID] = true
	}
	if !calleeIDs["helpers.cuh:warp_reduce"] {
		t.Fatalf("expected warp_reduce in Callees, got %+v", sl.Callees)
	}

	if !strings.Contains(strings.Join(sl.CallPaths, "\n"), "harness.cu:run_bench -> kernel.cu:launch_mla -> kernel.cu:mla_kernel") {
		t.Fatalf("expected full caller chain in CallPaths, got %+v", sl.CallPaths)
	}
	if !strings.Contains(sl.Markdown, "[PROTECTED]") {
		t.Fatalf("expected [PROTECTED] marker in Markdown:\n%s", sl.Markdown)
	}
}

func TestPythonTritonAndHelperDisambiguation(t *testing.T) {
	padSrc := strings.Join([]string{
		"EMBEDDED_CUDA = r\"\"\"",
		"#include <cuda_runtime.h>",
		"__global__ void helper_stub() {",
		"    int x = 0;",
		"    int y = x + 1;",
		"    int z = y + 2;",
		"    int a = z + 3;",
		"    int b = a + 4;",
		"    int c = b + 5;",
		"    int d = c + 6;",
		"    int e = d + 7;",
		"    int f = e + 8;",
		"    int g = f + 9;",
		"    int h = g + 10;",
		"    (void)h;",
		"}",
		"\"\"\"",
		"",
		"def _make_zero(out):",
		"    \"\"\"Clears the entire output buffer.\"\"\"",
		"    return out",
		"",
		"def _make_pad_scale(out):",
		"    \"\"\"Clears padding rows only.\"\"\"",
		"    return out",
		"",
		"@triton.autotune(",
		"    configs=[],",
		"    key=['N'],",
		")",
		"@triton.jit",
		"def fused_kernel(x_ptr, y_ptr, N):",
		"    return x_ptr",
		"",
		"def dispatch_moe(x, out, N):",
		"    fused_kernel[(1,)](x, out, N)",
		"    return _make_pad_scale(out)",
		"",
	}, "\n")

	g, err := BuildFromSources("/repo", map[string]string{"moe.py": padSrc})
	if err != nil {
		t.Fatalf("BuildFromSources: %v", err)
	}

	kindOf := func(name string) string {
		for _, s := range g.Symbols {
			if s.Name == name {
				return s.Kind
			}
		}
		return ""
	}
	if kindOf("EMBEDDED_CUDA") != "embedded_src" {
		t.Fatalf("expected EMBEDDED_CUDA as embedded_src, got %q (all=%+v)", kindOf("EMBEDDED_CUDA"), g.Symbols)
	}
	if kindOf("fused_kernel") != "kernel" {
		t.Fatalf("expected fused_kernel as kernel, got %q", kindOf("fused_kernel"))
	}

	sl := g.Slice(SliceOptions{Symbol: "dispatch_moe", Depth: 1, MaxBytes: 3600})
	calleeNames := make(map[string]bool)
	for _, c := range sl.Callees {
		calleeNames[c.Name] = true
	}
	if !calleeNames["fused_kernel"] || !calleeNames["_make_pad_scale"] {
		t.Fatalf("expected fused_kernel and _make_pad_scale in callees, got %+v", sl.Callees)
	}
	if calleeNames["_make_zero"] {
		t.Fatalf("did not expect uncalled _make_zero in callees: %+v", sl.Callees)
	}
}

func TestSliceStrictByteBudgetAndQuerySearch(t *testing.T) {
	var body strings.Builder
	body.WriteString("void big_dispatch(int *x) {\n")
	for i := 0; i < 80; i++ {
		body.WriteString("    x[0] += 1; // repeated work line for budget test\n")
	}
	body.WriteString("}\n\n")
	body.WriteString("void tiny_helper(int *x) { big_dispatch(x); }\n")

	g, err := BuildFromSources("/repo", map[string]string{"big.cpp": body.String()})
	if err != nil {
		t.Fatalf("BuildFromSources: %v", err)
	}

	sl := g.Slice(SliceOptions{Query: "big dispatch", Depth: 1, MaxBytes: 900})
	if len(sl.Matched) == 0 || sl.Matched[0].Name != "big_dispatch" {
		t.Fatalf("expected query match for big_dispatch, got %+v", sl.Matched)
	}
	if len(sl.Markdown) > 900 || sl.Bytes > 900 {
		t.Fatalf("strict byte budget violated: len=%d bytes=%d max=900", len(sl.Markdown), sl.Bytes)
	}
	if !sl.Truncated {
		t.Fatalf("expected Truncated=true under tight 900-byte budget")
	}
}

func TestRealRepoExamplesOutlineAndSlice(t *testing.T) {
	root := findRepoRoot(t)

	cudaDir := filepath.Join(root, "examples", "cuda_adapter")
	gCUDA, err := Build(cudaDir)
	if err != nil {
		t.Fatalf("Build cuda_adapter: %v", err)
	}
	outCUDA := gCUDA.Outline()
	if outCUDA.FileCount == 0 || outCUDA.SymbolCount == 0 {
		t.Fatalf("expected symbols in cuda_adapter, got %+v", outCUDA)
	}
	slCUDA := gCUDA.Slice(SliceOptions{Symbol: "axpby_scalar", Depth: 2, MaxBytes: 3600})
	if len(slCUDA.Matched) == 0 {
		t.Fatalf("expected axpby_scalar matched in cuda_adapter")
	}
	foundLauncher := false
	for _, b := range slCUDA.BlastRadius {
		if b.Name == "launch_kernel" {
			foundLauncher = true
		}
	}
	if !foundLauncher {
		t.Fatalf("expected launch_kernel in axpby_scalar blast radius, got %+v", slCUDA.BlastRadius)
	}

	fiDir := filepath.Join(root, "examples", "flashinfer_trace_adapter", "candidates")
	if _, statErr := os.Stat(fiDir); statErr == nil {
		gFI, err := Build(fiDir)
		if err != nil {
			t.Fatalf("Build flashinfer candidates: %v", err)
		}
		outFI := gFI.Outline()
		if outFI.FileCount == 0 || outFI.SymbolCount == 0 {
			t.Fatalf("expected symbols in flashinfer candidates, got %+v", outFI)
		}
	}
}

func findRepoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("could not locate go.mod")
		}
		dir = parent
	}
}

func TestBuildSkipsSymlinks(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	secretFile := filepath.Join(outside, "ext.cu")
	if err := os.WriteFile(secretFile, []byte("__global__ void leaked_sym() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "real.cu"), []byte("__global__ void real_sym() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretFile, filepath.Join(dir, "link.cu")); err != nil {
		t.Fatal(err)
	}
	g, err := Build(dir)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	for _, sym := range g.Symbols {
		if sym.Name == "leaked_sym" {
			t.Fatalf("expected symlink target to be skipped, found %+v", sym)
		}
	}
}
