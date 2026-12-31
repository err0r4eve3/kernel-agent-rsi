package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

// The name of the source file holds a host alias, which the public ID replaces. A second harvest finds
// the file again and must recognise the run that the dataset already holds.
func TestSecondHarvestDoesNotDuplicateAnAliasedRun(t *testing.T) {
	t.Parallel()
	ws := t.TempDir()
	src := filepath.Join(ws, "scratch", "notes", "lessons-win"+"home.jsonl")
	if err := os.MkdirAll(filepath.Dir(src), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(src, []byte(`{"op":"a","ratio":1.5}`+"\n"+`{"op":"b","ratio":2.5}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dataset := filepath.Join(ws, "dataset")
	for pass := 1; pass <= 3; pass++ {
		if _, err := HarvestCorpus(context.Background(), HarvestOptions{WorkspaceRoot: ws, DatasetDir: dataset, ScanRoots: []string{filepath.Join(ws, "scratch")}}); err != nil {
			t.Fatal(err)
		}
		if err := VerifyCorpusIntegrity(dataset); err != nil {
			t.Fatalf("pass %d: %v", pass, err)
		}
		runs, err := ReadCorpusRuns(dataset, "all")
		if err != nil {
			t.Fatal(err)
		}
		rows, err := ReadCorpusMeasurements(dataset, "all")
		if err != nil {
			t.Fatal(err)
		}
		if len(runs) != 1 || runs[0].MeasurementCount != 2 || len(rows) != 2 {
			t.Fatalf("pass %d: %d run(s) %+v and %d rows, want one run with 2 rows", pass, len(runs), runs, len(rows))
		}
	}
}
