package patch

import (
	"strings"
	"testing"
)

func TestApplyEditsPreservesPythonIndentationDelta(t *testing.T) {
	t.Parallel()
	src := strings.Join([]string{
		"def run(x):",
		"    for i in range(4):",
		"        acc = x + 1",
		"        out = acc * 2",
		"    return out",
	}, "\n")

	// LLM emits 4-space indentation instead of 8-space indentation inside loop body.
	got, err := ApplyEdits(src, []EditOp{{
		Search:  "    acc = x + 1\n    out = acc * 2",
		Replace: "    acc = x + 2\n    if i > 0:\n        acc = acc + 1\n    out = acc * 2",
	}})
	if err != nil {
		t.Fatalf("ApplyEdits failed: %v", err)
	}
	want := strings.Join([]string{
		"def run(x):",
		"    for i in range(4):",
		"        acc = x + 2",
		"        if i > 0:",
		"            acc = acc + 1",
		"        out = acc * 2",
		"    return out",
	}, "\n")
	if got != want {
		t.Fatalf("reindented source mismatch:\ngot:\n%s\nwant:\n%s", got, want)
	}
}

func TestCheckDelimiterBalanceCpp14DigitSeparatorsAndCharPrefixes(t *testing.T) {
	t.Parallel()
	cppSrc := `
#include <cuda_runtime.h>
__global__ void kern(float* out) {
    constexpr int kTile = 1'024;
    constexpr unsigned kMask = 0x1000'0000u;
    constexpr int kBin = 0b1010'0101;
    wchar_t openParen = L'(';
    char16_t openBrace = u'{';
    char32_t openBracket = U'[';
    if (threadIdx.x < kTile && openParen != 0 && openBrace != 0 && openBracket != 0) {
        out[threadIdx.x] = float(kMask & kBin);
    }
}
`
	if err := CheckDelimiterBalance(cppSrc); err != nil {
		t.Fatalf("expected valid C++14 digit separators and prefixed char literals to pass, got: %v", err)
	}
}

func TestParseTextEditProposalAllowsAnchorBlockWithRealEdit(t *testing.T) {
	t.Parallel()
	noopOnly := "<<<<<<< SEARCH\nx = 1\n=======\nx = 1\n>>>>>>> REPLACE"
	if _, err := ParseTextEditProposal(noopOnly); err == nil || !strings.Contains(err.Error(), "no-op") {
		t.Fatalf("expected single no-op block to fail, got err=%v", err)
	}

	withAnchor := strings.Join([]string{
		"METHOD anchor-test",
		"HYPOTHESIS keep context anchor intact while updating tile size",
		"<<<<<<< SEARCH",
		"def run(x):",
		"=======",
		"def run(x):",
		">>>>>>> REPLACE",
		"<<<<<<< SEARCH",
		"BLOCK = 64",
		"=======",
		"BLOCK = 128",
		">>>>>>> REPLACE",
	}, "\n")
	prop, err := ParseTextEditProposal(withAnchor)
	if err != nil {
		t.Fatalf("expected multi-block proposal with anchor block to succeed, got: %v", err)
	}
	if len(prop.Edits) != 2 || prop.Method != "anchor-test" {
		t.Fatalf("unexpected parsed proposal: %+v", prop)
	}
}
