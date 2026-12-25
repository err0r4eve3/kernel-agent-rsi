package patch

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseSearchReplaceAndApply(t *testing.T) {
	llm := `<think>I should widen vector loads from float to float4.</think>
Here is the minimal edit:
<<<<<<< SEARCH
  float v = in[idx];
  out[idx] = v * 2.0f;
=======
  float4 v = reinterpret_cast<const float4*>(in)[idx];
  reinterpret_cast<float4*>(out)[idx] = make_float4(v.x*2.0f, v.y*2.0f, v.z*2.0f, v.w*2.0f);
>>>>>>> REPLACE
`
	ops, err := ParseSearchReplaceBlocks(llm)
	if err != nil {
		t.Fatalf("ParseSearchReplaceBlocks: %v", err)
	}
	if len(ops) != 1 {
		t.Fatalf("expected 1 edit, got %d", len(ops))
	}
	src := "void k() {\n  float v = in[idx];\n  out[idx] = v * 2.0f;\n}\n"
	out, err := ApplyEdits(src, ops)
	if err != nil {
		t.Fatalf("ApplyEdits: %v", err)
	}
	if !strings.Contains(out, "float4") {
		t.Fatalf("expected float4 in output: %s", out)
	}
	// Ambiguous match must fail closed.
	dup := src + src
	if _, err := ApplyEdits(dup, ops); err == nil {
		t.Fatalf("expected ambiguous match error")
	}
}

func TestParseTextEditProposal(t *testing.T) {
	raw := "<think>check tile</think>\n```text\nCASE linear-T2048\nMETHOD widen-vec4\nHYPOTHESIS widen loads for bandwidth\n<<<<<<< SEARCH\n  float v = in[idx];\n=======\n  float v = in[idx] * 1.0f;\n>>>>>>> REPLACE\n```\n"
	prop, err := ParseTextEditProposal(raw)
	if err != nil {
		t.Fatalf("ParseTextEditProposal: %v", err)
	}
	if prop.TargetCase != "linear-T2048" || prop.Method != "widen-vec4" || prop.Hypothesis != "widen loads for bandwidth" || len(prop.Edits) != 1 {
		t.Fatalf("unexpected proposal: %+v", prop)
	}
	// No-op replacement must be rejected.
	noop := "<<<<<<< SEARCH\na = 1;\n=======\na = 1;\n>>>>>>> REPLACE\n"
	if _, err := ParseTextEditProposal(noop); err == nil {
		t.Fatalf("expected no-op error")
	}
	// Nested delimiter must be rejected.
	nested := "<<<<<<< SEARCH\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n"
	if _, err := ParseTextEditProposal(nested); err == nil {
		t.Fatalf("expected nested delimiter error")
	}
	// Trailing junk outside block must be rejected.
	junk := "<<<<<<< SEARCH\na = 1;\n=======\na = 2;\n>>>>>>> REPLACE\nextra prose\n"
	if _, err := ParseTextEditProposal(junk); err == nil {
		t.Fatalf("expected trailing junk error")
	}
}

func TestParamOverridesAllStyles(t *testing.T) {
	src := `#define BLOCK_M 64
constexpr int NUM_WARPS = 4;
const int tile = /* KARSI_PARAM:TILE_K */ 32;
int x = {{SPLIT_KV}};
`
	out, cnt, err := ApplyParamOverrides(src, map[string]string{
		"BLOCK_M":   "128",
		"NUM_WARPS": "8",
		"TILE_K":    "64",
		"SPLIT_KV":  "4",
	})
	if err != nil {
		t.Fatalf("ApplyParamOverrides: %v", err)
	}
	if cnt != 4 {
		t.Fatalf("expected 4 substitutions, got %d", cnt)
	}
	for _, want := range []string{"#define BLOCK_M 128", "constexpr int NUM_WARPS = 8;", "/* KARSI_PARAM:TILE_K */ 64;", "int x = 4;"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
}

func TestDelimiterBalanceAndApplyToFile(t *testing.T) {
	if err := CheckDelimiterBalance(`void k(){ char* s = "{{{"; /* ) */ }`); err != nil {
		t.Fatalf("unexpected false positive: %v", err)
	}
	// Python/Triton `#` comments containing unmatched delimiters must not fail.
	if err := CheckDelimiterBalance("def k(x):\n    # unclosed { (\n    return (x + 1)\n"); err != nil {
		t.Fatalf("unexpected python comment false positive: %v", err)
	}
	// C `#define` with an unclosed brace must still be caught.
	if err := CheckDelimiterBalance("#define OPEN {\nvoid k() { }\n"); err == nil {
		t.Fatalf("expected unclosed brace error from #define")
	}
	if err := CheckDelimiterBalance(`void k() { if (a[0] == 1) { return; }`); err == nil {
		t.Fatalf("expected unclosed brace error")
	}
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "ctrl.cu")
	cand := filepath.Join(dir, "cand.cu")
	orig := "#define TILE 32\nvoid k() { int x = TILE; }\n"
	_ = os.WriteFile(ctrl, []byte(orig), 0o644)
	if err := ApplyToFile(ctrl, cand, nil, map[string]string{"TILE": "64"}); err != nil {
		t.Fatalf("ApplyToFile: %v", err)
	}
	cb, _ := os.ReadFile(ctrl)
	if string(cb) != orig {
		t.Fatalf("control file was mutated!")
	}
	kb, _ := os.ReadFile(cand)
	if !strings.Contains(string(kb), "#define TILE 64") {
		t.Fatalf("unexpected candidate: %s", string(kb))
	}
}

func TestParamOverridesPythonTriton(t *testing.T) {
	src := `def run():
    BLOCK_TOK = 32  # token block size
    BLOCK_DCKV = 128 # KARSI_PARAM:BLOCK_DCKV
    _kernel[grid](
        x,
        num_warps=4,
        num_stages=2)
`
	out, cnt, err := ApplyParamOverrides(src, map[string]string{
		"BLOCK_TOK":  "16",
		"BLOCK_DCKV": "64",
		"num_warps":  "8",
		"num_stages": "3",
	})
	if err != nil {
		t.Fatalf("ApplyParamOverrides python: %v", err)
	}
	if cnt != 4 {
		t.Fatalf("expected 4 substitutions, got %d\n%s", cnt, out)
	}
	for _, want := range []string{"BLOCK_TOK = 16  # token block size", "BLOCK_DCKV = 64 # KARSI_PARAM:BLOCK_DCKV", "num_warps=8,", "num_stages=3)"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
}

func TestDelimiterBalanceUnclosedCommentRawStringAndTripleQuotes(t *testing.T) {
	if err := CheckDelimiterBalance("void k() { /* unclosed"); err == nil {
		t.Fatalf("expected unclosed block comment error")
	}
	if err := CheckDelimiterBalance(`const char* s = R"tok({[( unmatched)tok"; void k() {}`); err != nil {
		t.Fatalf("expected C++ raw string delimiters ignored: %v", err)
	}
	if err := CheckDelimiterBalance("def f():\n    \"\"\"unmatched { ( [\"\"\"\n    return 1\n"); err != nil {
		t.Fatalf("expected Python triple-quoted delimiters ignored: %v", err)
	}
	if _, _, err := ApplyParamOverrides("#define BLOCK_M 16\n", map[string]string{"BLOCK_M": "32\n#define BAD 1"}); err == nil {
		t.Fatalf("expected newline injection rejected in ApplyParamOverrides")
	}
}

// A Codex submission on real hardware was refused with "unclosed '('", because // was read as a comment.
func TestPythonFloorDivisionIsNotAComment(t *testing.T) {
	src := "import triton.language as tl\n\ndef merge(H, S):\n    rows = (pid // H * S + tl.arange(0, S)) * H\n    return rows  # ( not code\n"
	if err := CheckDelimiterBalance(src); err != nil {
		t.Fatalf("valid Python refused: %v", err)
	}
	if err := CheckDelimiterBalance(strings.Replace(src, "S)) * H", "S) * H", 1)); err == nil {
		t.Fatal("a missing parenthesis after // was not found")
	}
	other := strings.Replace(src, "H * S", "H * 2", 1)
	if CanonicalCodeHash(src) == CanonicalCodeHash(other) {
		t.Fatal("two kernels that differ after // count as the same code")
	}
	if CanonicalCodeHash(src) != CanonicalCodeHash(strings.Replace(src, "# ( not code", "# note", 1)) {
		t.Fatal("a changed comment counts as new code")
	}
}
