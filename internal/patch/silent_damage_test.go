package patch

import (
	"strings"
	"testing"
)

// The search text differs from the source in its spacing and its indentation. The statement must stay
// in the loop: outside it, the kernel is still valid Python and computes something else.
func TestLooseMatchKeepsTheIndentationOfTheSource(t *testing.T) {
	t.Parallel()
	src := "def f(x):\n    for i in range(4):\n        y = i\n        x  =  x + i\n    return x\n"
	want := strings.Replace(src, "x  =  x + i", "x = x + 2 * i", 1)
	for _, indent := range []string{"", "    ", "        ", "            "} {
		got, err := ApplyEdits(src, []EditOp{{Search: indent + "x = x + i", Replace: indent + "x = x + 2 * i"}})
		if err != nil || got != want {
			t.Errorf("indent %d: err=%v got:\n%s", len(indent), err, got)
		}
	}
}

func TestLooseParserRejectsABlockWithoutItsEndMarker(t *testing.T) {
	t.Parallel()
	text := "Some prose.\n<<<<<<< SEARCH\na\n=======\nb\n<<<<<<< SEARCH\nc\n=======\nd\n>>>>>>> REPLACE\n"
	if ops, err := ParseSearchReplaceBlocks(text); err == nil {
		t.Fatalf("the markers became source text: %+v", ops)
	}
}

func TestBalanceFollowsPreprocessorBranches(t *testing.T) {
	t.Parallel()
	const branches = "void f() {\n#ifdef A\n  if (a) {\n#elif B\n  if (b) {\n#else\n  {\n#endif\n    g();\n  }\n}\n"
	pairs := "#ifdef A\nvoid f() {\n#else\nint x;\n#endif\n  g();\n#ifdef A\n}\n#endif\n"
	for name, src := range map[string]string{
		"one block per branch":        branches,
		"nested":                      "#if X\n" + branches + "#else\nint y;\n#endif\n",
		"opened and closed in pairs":  pairs,
		"apostrophe in a directive":   "void f() {\n#ifndef A\n#error can't build\n#endif\n  char c = 'x';\n}\n",
		"char literals and separator": "void f() { char c = '\\''; int n = 1'000; char d = '{'; }\n",
	} {
		if err := CheckDelimiterBalance(src); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, src := range map[string]string{
		"first branch broken":       strings.Replace(branches, "if (a) {", "if (a {", 1),
		"last branch broken":        strings.Replace(branches, "#else\n  {", "#else\n  {(", 1),
		"code after the branches":   branches + "}\n",
		"behind a stray apostrophe": "#ifndef A\n#error can't build\n#endif\nvoid f() { g(; }\n",
	} {
		if err := CheckDelimiterBalance(src); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestOverrideChangesCodeOrFails(t *testing.T) {
	t.Parallel()
	for name, c := range map[string]struct{ src, key string }{
		"python comment":   {"import triton\n# try num_warps=4, later\n", "num_warps"},
		"c comment":        {"#include <x>\n// TILE_N=4, slow\nconst int TILE_N{4};\n", "TILE_N"},
		"multi-line macro": {"#define TILE_N (4 + \\\n  12)\n", "TILE_N"},
	} {
		if got, n, err := ApplyParamOverrides(c.src, map[string]string{c.key: "8"}); err == nil {
			t.Errorf("%s: %d replacement(s) reported:\n%s", name, n, got)
		}
	}
	src := "import triton\nrun(num_warps=4)  # num_warps=4, measured\n"
	got, n, err := ApplyParamOverrides(src, map[string]string{"num_warps": "8"})
	if err != nil || n != 1 || got != "import triton\nrun(num_warps=8)  # num_warps=4, measured\n" {
		t.Fatalf("n=%d err=%v got:\n%s", n, err, got)
	}
}
