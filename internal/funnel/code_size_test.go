package funnel

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCodeSizeReadsBinariesOnly(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if n, ok := CodeSize(exe); !ok || n < 1000 {
		t.Errorf("test binary: %d %v", n, ok)
	}
	ir := filepath.Join(t.TempDir(), "k.ptx")
	if err := os.WriteFile(ir, []byte(".version 8.0"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{ir, "", "missing"} {
		if n, ok := CodeSize(p); ok || n != 0 {
			t.Errorf("%q: %d %v", p, n, ok)
		}
	}
}
