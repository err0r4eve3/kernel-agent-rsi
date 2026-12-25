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
