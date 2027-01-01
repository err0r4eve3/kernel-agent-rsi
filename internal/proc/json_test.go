package proc

import (
	"math"
	"os"
	"path/filepath"
	"strings"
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

func TestAJSONLineHoldsOneValue(t *testing.T) {
	type row struct {
		ID string `json:"id"`
	}
	p := filepath.Join(t.TempDir(), "rows.jsonl")
	for _, c := range []struct {
		name, text  string
		some, whole bool
	}{
		{"rows and a blank line", "{\"id\":\"a\"}\n\n{\"id\":\"b\"}\n", true, true},
		{"a field of a later version", "{\"id\":\"a\"}\n{\"id\":\"b\",\"later\":1}\n", true, false},
		{"two values on one line", "{\"id\":\"a\"}\n{\"id\":\"b\"} {\"id\":\"c\"}\n", false, false},
		{"a line that was cut off", "{\"id\":\"a\"}\n{\"id\":\n", false, false},
	} {
		if err := os.WriteFile(p, []byte(c.text), 0o600); err != nil {
			t.Fatal(err)
		}
		for reader, want := range map[string]bool{"ReadJSONL": c.some, "ReadAllOfJSONL": c.whole} {
			read := ReadJSONL[row]
			if reader == "ReadAllOfJSONL" {
				read = ReadAllOfJSONL[row]
			}
			rows, err := read(p)
			if want && (err != nil || len(rows) != 2) {
				t.Errorf("%s of %s = %v, %v", reader, c.name, rows, err)
			}
			if !want && (err == nil || !strings.Contains(err.Error(), "rows.jsonl:2")) {
				t.Errorf("%s of %s: the error %v does not name line 2", reader, c.name, err)
			}
		}
	}
}
