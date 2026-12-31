package proc

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestWriteJSONKeepsTheOldDocumentWhenItCannotEncode(t *testing.T) {
	p := filepath.Join(t.TempDir(), "new", "doc.json")
	if err := WriteJSON(p, map[string]string{"when": "k < 4 && n > 2"}, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := WriteJSON(p, math.NaN(), 0o600); err == nil {
		t.Error("a value that has no JSON form gave no error")
	}
	b, err := os.ReadFile(p)
	if err != nil || string(b) != "{\n  \"when\": \"k < 4 && n > 2\"\n}\n" {
		t.Errorf("document = %q, %v", b, err)
	}
	if info, err := os.Stat(p); err != nil || info.Mode().Perm() != 0o600 {
		t.Errorf("mode = %v, %v", info.Mode(), err)
	}
}

func TestIsHex(t *testing.T) {
	for s, want := range map[string]bool{"": false, "09afAF": true, "ab cd": false, "abxcd": false, "g": false} {
		if IsHex(s) != want {
			t.Errorf("IsHex(%q) = %v", s, !want)
		}
	}
}
