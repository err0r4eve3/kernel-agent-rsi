package patch

import "testing"

func TestIsPythonIgnoresProse(t *testing.T) {
	for src, want := range map[string]bool{
		"import torch\n\ndef run(x):\n    return x // 2\n":                                                  true,
		"from triton import language as tl\n":                                                               true,
		"import numpy as np, math  # both\r\n":                                                              true,
		"/*\nfrom the paper we import the split\nimport the tables first\n*/\nint f(int a) { return a; }\n": false,
		"import std;\nint f() { return 1; }\n":                                                              false,
		"#include <cuda.h>\n/*\nimport torch\n*/\nvoid f();\n":                                              false,
	} {
		if got := IsPython(src); got != want {
			t.Errorf("IsPython(%q) = %v, want %v", src, got, want)
		}
	}
	kernel := "/*\nfrom the paper we import the split\n*/\n// don't merge (yet\nint f(int a) { return a; }\n"
	if err := CheckDelimiterBalance(kernel); err != nil {
		t.Errorf("a valid C kernel was rejected: %v", err)
	}
}
