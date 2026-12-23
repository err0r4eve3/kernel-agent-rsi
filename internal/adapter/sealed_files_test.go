package adapter

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestSealedFilesOfTheExampleAdapter(t *testing.T) {
	dir, err := filepath.Abs("../../examples/c_cpu_adapter")
	if err != nil {
		t.Fatal(err)
	}
	files, err := SealedFiles(filepath.Join(dir, "adapter-spec.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"adapter-spec.json", "harness.c", "reference.c"} {
		if !slices.Contains(files, filepath.Join(dir, name)) {
			t.Errorf("%s is not sealed: %v", name, files)
		}
	}
}

func TestSealedFilesRejectsAMissingHarness(t *testing.T) {
	spec := filepath.Join(t.TempDir(), "spec.json")
	if err := os.WriteFile(spec, []byte(`{"bench_cmd":["x"],"harness_files":["gone.c"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SealedFiles(spec); err == nil {
		t.Fatal("a missing harness file was accepted")
	}
}
