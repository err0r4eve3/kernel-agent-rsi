package patch

import "testing"

func TestCanonicalCodeHashStripsPythonAndCComments(t *testing.T) {
	pyBase := "def f(x):\n    return x + 1\n"
	pyComment := "# header comment\ndef f(x):  # inline note\n    \n    return x + 1\n"
	if CanonicalCodeHash(pyBase) != CanonicalCodeHash(pyComment) {
		t.Fatalf("Python comment-only edit changed canonical hash")
	}

	pyReal := "def f(x):\n    return x + 2\n"
	if CanonicalCodeHash(pyBase) == CanonicalCodeHash(pyReal) {
		t.Fatalf("real Python edit collided on canonical hash")
	}

	pyTriple1 := "s = \"\"\"# keep me\nline2\"\"\"\ndef f(): return 1\n"
	pyTriple2 := "s = \"\"\"# changed\nline2\"\"\"\ndef f(): return 1\n"
	if CanonicalCodeHash(pyTriple1) == CanonicalCodeHash(pyTriple2) {
		t.Fatalf("triple-quoted string content should be preserved")
	}

	cBase := "#define BLOCK 64\n__global__ void k() {}\n"
	cComment := "#define BLOCK 64\n// comment\n/* block */\n__global__ void k() {}\n"
	cChanged := "#define BLOCK 128\n__global__ void k() {}\n"
	if CanonicalCodeHash(cBase) != CanonicalCodeHash(cComment) {
		t.Fatalf("C comment-only edit changed canonical hash")
	}
	if CanonicalCodeHash(cBase) == CanonicalCodeHash(cChanged) {
		t.Fatalf("preprocessor #define change should change canonical hash")
	}

	cSpaceDef1 := "# define BLOCK 64\n#if(1)\n#define CAT(a, b) a##b\n#endif\n"
	cSpaceDef2 := "# define BLOCK 128\n#if(1)\n#define CAT(a, b) a##b\n#endif\n"
	cIfDiff := "# define BLOCK 64\n#if(0)\n#define CAT(a, b) a##b\n#endif\n"
	cPasteDiff := "# define BLOCK 64\n#if(1)\n#define CAT(a, b) a##c\n#endif\n"
	if CanonicalCodeHash(cSpaceDef1) == CanonicalCodeHash(cSpaceDef2) {
		t.Fatalf("# define value change must change canonical hash")
	}
	if CanonicalCodeHash(cSpaceDef1) == CanonicalCodeHash(cIfDiff) {
		t.Fatalf("#if(...) condition change must change canonical hash")
	}
	if CanonicalCodeHash(cSpaceDef1) == CanonicalCodeHash(cPasteDiff) {
		t.Fatalf("macro ## token-paste body change must change canonical hash")
	}

	pyInLoop := "def f():\n    for i in range(3):\n        x = i\n        return x\n"
	pyOutLoop := "def f():\n    for i in range(3):\n        x = i\n    return x\n"
	if CanonicalCodeHash(pyInLoop) == CanonicalCodeHash(pyOutLoop) {
		t.Fatalf("Python indentation change (return inside vs outside loop) must change canonical hash")
	}

	pyStr1 := "def f():\n    return \"a   b\"\n"
	pyStr2 := "def f():\n    return \"a b\"\n"
	if CanonicalCodeHash(pyStr1) == CanonicalCodeHash(pyStr2) {
		t.Fatalf("whitespace inside string literal must change canonical hash")
	}
}
