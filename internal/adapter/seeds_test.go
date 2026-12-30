package adapter

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSingleCaseAdapterExpandsCasesPlaceholderInCompileCmd(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	src := filepath.Join(tmp, "cand.py")
	_ = os.WriteFile(src, []byte("x = 1\n"), 0o644)
	casesLog := filepath.Join(tmp, "cases.txt")
	spec := CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "printf '%s' \"$1\" > \"$2\" && cp \"$3\" \"$4\"", "sh", "{cases}", casesLog, "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "printf '{\"samples_us\":[10.0,10.1],\"pre_call_flushes\":2}\\n'"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)

	var out bytes.Buffer
	err := runCmdAdapterSingle(context.Background(), specPath, "compile", []string{"--source", src, "--case", "6", "--cache-dir", filepath.Join(tmp, "cache")}, &out)
	if err != nil {
		t.Fatalf("single-case compile with {cases}: %v", err)
	}
	got, _ := os.ReadFile(casesLog)
	if strings.TrimSpace(string(got)) != "6" {
		t.Fatalf("expected {cases} expanded to \"6\" in single-case run, got %q", string(got))
	}
}

func TestNamedSeedOffsetsNeverCollideBetweenSearchAndConfirmation(t *testing.T) {
	t.Parallel()
	base := 20260101
	confirmBase := base + ConfirmSeedOffset
	seenSearch := make(map[int]string)
	for caseID := 1; caseID <= 1024; caseID++ {
		sA := base + caseID
		sB := sA + QueryBSeedOffset
		sR := sA + ReplaySeedOffset
		for tag, s := range map[string]int{"search_A": sA, "search_B": sB, "search_replay": sR} {
			if prev, dup := seenSearch[s]; dup {
				t.Fatalf("search seed collision at case %d (%s=%d) with %s", caseID, tag, s, prev)
			}
			seenSearch[s] = tag
		}
	}
	for caseID := 1; caseID <= 1024; caseID++ {
		cA := confirmBase + caseID
		cB := cA + QueryBSeedOffset
		cR := cA + ReplaySeedOffset
		for tag, s := range map[string]int{"confirm_A": cA, "confirm_B": cB, "confirm_replay": cR} {
			if prev, hit := seenSearch[s]; hit {
				t.Fatalf("confirmation seed %s=%d (case %d) collided with search seed %s", tag, s, caseID, prev)
			}
		}
	}
}
