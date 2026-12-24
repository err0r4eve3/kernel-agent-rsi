package patch

import (
	"reflect"
	"strings"
	"testing"
)

func TestDiscoverKnobsCUDAAndProtected(t *testing.T) {
	src := `// KARSI-PROTECTED-START
#define BLOCK_PROTECTED 64
// KARSI-PROTECTED-END
#define BLOCK_M 64
#define TILE_N 128
static constexpr int SPLIT_K = 4;
#define UNRELATED_MAGIC 12345
`
	knobs := DiscoverKnobs(src)
	if len(knobs) != 3 {
		t.Fatalf("expected 3 knobs, got %d: %+v", len(knobs), knobs)
	}
	names := []string{knobs[0].Name, knobs[1].Name, knobs[2].Name}
	want := []string{"BLOCK_M", "TILE_N", "SPLIT_K"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("names=%v want=%v", names, want)
	}
	if knobs[0].Values[0] != "64" {
		t.Fatalf("expected current value first, got %v", knobs[0].Values)
	}
}

func TestDiscoverKnobsTritonAndEvolveBlock(t *testing.T) {
	src := `
BLOCK_OUTSIDE = 16
# EVOLVE-BLOCK-START
BLOCK_TOK = 32
TILE_N: int = 512  # typed constant
def run(x):
    group_size = 1
    BLOCK_LOCAL = 64
    k[(1,)](x, num_warps=4, num_stages=2)
# EVOLVE-BLOCK-END
`
	knobs := DiscoverKnobs(src)
	if len(knobs) != 4 {
		t.Fatalf("expected 4 knobs inside EVOLVE-BLOCK, got %d: %+v", len(knobs), knobs)
	}
	names := []string{knobs[0].Name, knobs[1].Name, knobs[2].Name, knobs[3].Name}
	want := []string{"num_warps", "num_stages", "BLOCK_TOK", "TILE_N"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("names=%v want=%v", names, want)
	}
	out, n, err := ApplyParamOverrides(src, map[string]string{"TILE_N": "1024"})
	if err != nil || n != 1 || !strings.Contains(out, "TILE_N: int = 1024  # typed constant") {
		t.Fatalf("ApplyParamOverrides typed constant failed: n=%d err=%v out=%s", n, err, out)
	}
}

func TestAutoRepairEditsFenceAndIndent(t *testing.T) {
	src := "void k() {\n    int tile = 32;\n    float x = 1.0f;\n}\n"
	edits := []EditOp{
		{
			Search:  "```cuda\nint tile = 32;\n```",
			Replace: "```cuda\nint tile = 64;\n```",
		},
	}
	repaired, notes := AutoRepairEdits(src, edits)
	if len(notes) < 2 {
		t.Fatalf("expected repair notes for fence and indent, got %v", notes)
	}
	out, err := ApplyEdits(src, repaired)
	if err != nil {
		t.Fatalf("ApplyEdits after AutoRepairEdits failed: %v", err)
	}
	if !strings.Contains(out, "    int tile = 64;") {
		t.Fatalf("expected preserved indentation, got:\n%s", out)
	}
}

func TestAutoRepairJSONText(t *testing.T) {
	raw := "\uFEFF{“a”: 1, “b”: [2, 3,],}"
	got := AutoRepairJSONText(raw)
	want := `{"a": 1, "b": [2, 3]}`
	if got != want {
		t.Fatalf("got=%q want=%q", got, want)
	}
}
