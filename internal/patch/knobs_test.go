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
			Search:  "```cuda\nint tile = 32;\nfloat x = 1.0f;\n```",
			Replace: "```cuda\nint tile = 64;\nfloat x = 2.0f;\n```",
		},
	}
	repaired, notes := AutoRepairEdits(src, edits)
	var sawFence, sawIndent bool
	for _, note := range notes {
		low := strings.ToLower(note)
		if strings.Contains(low, "fence") {
			sawFence = true
		}
		if strings.Contains(low, "indent") {
			sawIndent = true
		}
	}
	if !sawFence || !sawIndent {
		t.Fatalf("expected repair notes for both fence and indent, got %v", notes)
	}
	out, err := ApplyEdits(src, repaired)
	if err != nil {
		t.Fatalf("ApplyEdits after AutoRepairEdits failed: %v", err)
	}
	if !strings.Contains(out, "    int tile = 64;\n    float x = 2.0f;") {
		t.Fatalf("expected preserved indentation on both lines, got:\n%s", out)
	}
}

func TestDiscoverKnobsMatrixDotAndLaunchKwargs(t *testing.T) {
	cdroSrc := `
@triton.jit
def _glm_chunked_kernel(Q, K, HPQ: tl.constexpr, CS: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BD: tl.constexpr):
    for i in range(0, tl.cdiv(DK, BD)):
        attn = tl.dot(q, k)

class Model:
    def __init__(self, chunk_size: int = 64):
        self.chunk_size = chunk_size
    def forward(self, q, k):
        _glm_chunked_kernel[(1,)](q, k, HPQ=2, CS=64, DK=128, DV=128, BD=64, num_warps=8, num_stages=1)
`
	knobs := DiscoverKnobs(cdroSrc)
	got := map[string][]string{}
	for _, k := range knobs {
		got[k.Name] = k.Values
	}
	if _, ok := got["BD"]; !ok {
		t.Fatalf("expected BD launch kwarg discovered, got %+v", knobs)
	}
	for _, forbidden := range []string{"HPQ", "CS", "DK", "DV", "chunk_size"} {
		if _, bad := got[forbidden]; bad {
			t.Fatalf("unexpected non-knob %q discovered: %+v", forbidden, knobs)
		}
	}
	warps, ok := got["num_warps"]
	if !ok || len(warps) == 0 {
		t.Fatalf("expected num_warps knob discovered, got %+v", knobs)
	}
	for _, w := range warps {
		if w == "1" || w == "2" {
			t.Fatalf("tl.dot kernel with num_warps=8 must not sweep %q: %v", w, warps)
		}
	}
	if !reflect.DeepEqual(got["num_stages"], []string{"1", "2"}) {
		t.Fatalf("tl.dot num_stages=%v want=[1 2]", got["num_stages"])
	}

	dsaSrc := `
def run(q, k):
    _dsa_scan[(8, 1)](q, k, HEADS=16, DN=512, DP=64, DC=128, BN=32, TOPK=2048, num_warps=8, num_stages=1)
`
	dsaKnobs := DiscoverKnobs(dsaSrc)
	dsaNames := map[string]bool{}
	for _, k := range dsaKnobs {
		dsaNames[k.Name] = true
	}
	if !dsaNames["BN"] {
		t.Fatalf("expected BN launch kwarg discovered in DSA, got %+v", dsaKnobs)
	}
	for _, skip := range []string{"HEADS", "DN", "DP", "DC", "TOPK"} {
		if dsaNames[skip] {
			t.Fatalf("unexpected non-knob %q discovered in DSA: %+v", skip, dsaKnobs)
		}
	}
}

func TestDiscoverKnobsSkipsDeadNumStagesOnLoopFreeTriton(t *testing.T) {
	loopFree := `
NUM_STAGES = 1
@triton.jit
def _gdn_chunk_fwd(
    Q, K, V,
    BK: tl.constexpr,
):
    # for i in range(4): comment must not count as a loop
    q = tl.load(Q)
    tl.store(V, q)

def forward(q, k, v):
    _gdn_chunk_fwd[(1,)](q, k, v, BK=64, num_warps=4, num_stages=1)
`
	if !HasTritonJITWithoutLoops(loopFree) {
		t.Fatalf("expected loop-free @triton.jit detected")
	}
	for _, k := range DiscoverKnobs(loopFree) {
		if IsStageKnobName(k.Name) {
			t.Fatalf("expected dead stage knob %q skipped on loop-free @triton.jit, got %+v", k.Name, DiscoverKnobs(loopFree))
		}
	}
	edited := strings.Replace(loopFree, "NUM_STAGES = 1", "NUM_STAGES = 2", 1)
	edited = strings.Replace(edited, "num_stages=1", "num_stages=3", 1)
	if CanonicalTritonEquivHash(loopFree) != CanonicalTritonEquivHash(edited) {
		t.Fatalf("expected dead num_stages change to hash identically on loop-free @triton.jit")
	}

	withLoop := strings.Replace(loopFree, "tl.store(V, q)", "for i in range(2):\n        tl.store(V + i, q)", 1)
	if HasTritonJITWithoutLoops(withLoop) {
		t.Fatalf("expected loop-bearing @triton.jit NOT classified as loop-free")
	}
	foundStage := false
	for _, k := range DiscoverKnobs(withLoop) {
		if k.Name == "num_stages" {
			foundStage = true
		}
	}
	if !foundStage {
		t.Fatalf("expected num_stages preserved on loop-bearing @triton.jit, got %+v", DiscoverKnobs(withLoop))
	}

	// NUM_STAGES referenced in indexing/computation on loop-free @triton.jit must NOT be normalized away.
	indexedLoopFree := `
NUM_STAGES = 2
@triton.jit
def _indexed(Q, V):
    q = tl.load(Q + NUM_STAGES)
    tl.store(V, q)

def forward(q, v):
    _indexed[(1,)](q, v, num_warps=4, num_stages=1)
`
	indexedChanged := strings.Replace(indexedLoopFree, "NUM_STAGES = 2", "NUM_STAGES = 4", 1)
	if CanonicalTritonEquivHash(indexedLoopFree) == CanonicalTritonEquivHash(indexedChanged) {
		t.Fatalf("expected NUM_STAGES used in indexing to produce distinct CanonicalTritonEquivHash")
	}
}
