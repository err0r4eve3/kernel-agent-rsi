package patch

import (
	"strings"
	"testing"
)

func TestCollapsedWhitespaceFallbackAndAmbiguity(t *testing.T) {
	src := "int main() {\n    float  x  =   a  +  b;\n    return 0;\n}\n"
	out, err := ApplyEdits(src, []EditOp{{
		Search:  "float x = a + b;",
		Replace: "float x = a * b;",
	}})
	if err != nil {
		t.Fatalf("expected collapsed-ws match to succeed, got err: %v", err)
	}
	if !strings.Contains(out, "float x = a * b;") {
		t.Fatalf("unexpected output: %s", out)
	}

	dup := "void f() {\n  float  x = a + b;\n  float x   =   a + b;\n}\n"
	if _, err := ApplyEdits(dup, []EditOp{{Search: "float x = a + b;", Replace: "float x = 0;"}}); err == nil {
		t.Fatalf("expected ambiguous collapsed-ws match to fail closed")
	}
}

func TestOutlineErrorWindowAndFocusedSource(t *testing.T) {
	src := strings.Join([]string{
		"#define BLOCK_M 64",
		"constexpr int NUM_WARPS = 4;",
		"__device__ float helper(float x) {",
		"    return x * 2.0f;",
		"}",
		"__global__ void mla_decode(float* out, int n) {",
		"    int i = threadIdx.x;",
		"    float acc = 0.0f;",
		"    if (i < n) {",
		"        acc = helper(out[i]);",
		"    }",
		"    out[i] = acc;",
		"}",
	}, "\n")

	ol := ExtractOutline(src)
	if len(ol.Knobs) < 2 {
		t.Fatalf("expected >= 2 knobs, got %+v", ol.Knobs)
	}
	if len(ol.Funcs) != 2 || ol.Funcs[1].Name != "mla_decode" || ol.Funcs[1].Kind != "__global__" {
		t.Fatalf("unexpected outline funcs: %+v", ol.Funcs)
	}

	win := extractErrorWindow(src, []int{10}, 1)
	if !strings.Contains(win, "  10:         acc = helper(out[i]);") {
		t.Fatalf("unexpected error window:\n%s", win)
	}

	big := src + "\n" + strings.Repeat("// padding line for size cap testing\n", 120)
	focused := formatFocusedSource(big, 320, []int{10})
	if len(focused) > 320 {
		t.Fatalf("focused source exceeded maxBytes: %d > 320", len(focused))
	}
	if !strings.Contains(focused, "BLOCK_M") || !strings.Contains(focused, "mla_decode") {
		t.Fatalf("expected outline in focused source:\n%s", focused)
	}
}

func TestRecombineDiffsOrthogonalAndOverlap(t *testing.T) {
	base := strings.Join([]string{
		"#define BLOCK_M 64",
		"__global__ void k(float* out) {",
		"    int i = threadIdx.x;",
		"    float scale = 1.0f;",
		"    out[i] = out[i] * scale;",
		"}",
	}, "\n")

	candA := strings.Replace(base, "#define BLOCK_M 64", "#define BLOCK_M 128", 1)
	candB := strings.Replace(base, "float scale = 1.0f;", "float scale = 1.442695f;", 1)

	merged, ok, sum := recombineDiffs(base, candA, candB)
	if !ok {
		t.Fatalf("expected orthogonal crossover to succeed: %s", sum)
	}
	if !strings.Contains(merged, "#define BLOCK_M 128") || !strings.Contains(merged, "1.442695f") {
		t.Fatalf("merged missing expected edits:\n%s", merged)
	}

	// Overlapping edits must be rejected.
	candC := strings.Replace(base, "#define BLOCK_M 64", "#define BLOCK_M 32", 1)
	if _, ok, _ := recombineDiffs(base, candA, candC); ok {
		t.Fatalf("expected overlapping crossover to be rejected")
	}

	// Broken delimiter balance must be rejected.
	candBad := strings.Replace(base, "float scale = 1.0f;", "float scale = (1.0f;", 1)
	if _, ok, _ := recombineDiffs(base, candA, candBad); ok {
		t.Fatalf("expected unbalanced crossover to be rejected")
	}
}
