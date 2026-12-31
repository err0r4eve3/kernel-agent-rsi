package patch

import (
	"strings"
	"testing"
)

// A Python file may hold C source in a string. It is still Python, where // divides: two files that
// divide by different numbers must not share an identity.
func TestPythonWithEmbeddedCKeepsItsIdentity(t *testing.T) {
	t.Parallel()
	src := "import torch\nSRC = \"\"\"\n#include <cuda_runtime.h>\nvoid f() {}\n\"\"\"\ndef tile(n):\n    return n // 2\n"
	if !IsPython(src) {
		t.Error("taken for C")
	}
	if CanonicalCodeHash(src) == CanonicalCodeHash(strings.Replace(src, "n // 2", "n // 4", 1)) {
		t.Error("n // 2 and n // 4 have the same identity")
	}
	if IsPython("/* usage:\nimport torch\n*/\n#include <cuda_runtime.h>\nvoid f() {}\n") {
		t.Error("a C file with Python in a comment was taken for Python")
	}
}

// Every spelling that knob discovery obeys must also bind the lock check.
func TestEveryMarkerSpellingLocks(t *testing.T) {
	t.Parallel()
	for _, begin := range []string{"BEGIN", "START"} {
		for _, form := range [][2]string{{"// ", ""}, {"# ", ""}, {"/* ", " */"}} {
			mark := func(name, end string) string { return form[0] + name + "-" + end + form[1] + "\n" }
			for _, name := range []string{"KARSI-LOCKED", "KARSI-PROTECTED"} {
				src := "a = 1\n" + mark(name, begin) + "b = 1\n" + mark(name, "END")
				if len(ValidateLockedRegions(src, strings.Replace(src, "b = 1", "b = 2", 1), LockPolicy{})) == 0 {
					t.Errorf("%q does not lock its region", mark(name, begin))
				}
				if v := ValidateLockedRegions(src, strings.Replace(src, "a = 1", "a = 2", 1), LockPolicy{}); len(v) > 0 {
					t.Errorf("%q: a change outside was refused: %v", mark(name, begin), v)
				}
			}
			for _, name := range []string{"KARSI-EVOLVE", "KARSI-EDITABLE", "EVOLVE-BLOCK"} {
				src := "a = 1\n" + mark(name, begin) + "b = 1\n" + mark(name, "END")
				if len(ValidateLockedRegions(src, strings.Replace(src, "a = 1", "a = 2", 1), LockPolicy{})) == 0 {
					t.Errorf("%q does not lock the code outside", mark(name, begin))
				}
			}
		}
	}
}

func TestDamagedMarkersInTheParentAreReported(t *testing.T) {
	t.Parallel()
	for _, src := range []string{"# KARSI-LOCKED-BEGIN\na = 1\n", "a = 1\n# KARSI-EVOLVE-END\n"} {
		v := ValidateLockedRegions(src, strings.Replace(src, "a = 1", "a = 2", 1), LockPolicy{})
		if len(v) != 1 || !strings.Contains(v[0].Message, "parent") {
			t.Errorf("%q: %v", src, v)
		}
	}
}
