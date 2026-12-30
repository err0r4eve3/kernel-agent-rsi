package adapter

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestSealedFilesOfTheExampleAdapter(t *testing.T) {
	t.Parallel()
	dir, err := filepath.Abs("../../examples/c_cpu_adapter")
	if err != nil {
		t.Fatal(err)
	}
	files, _, err := SealedFiles(filepath.Join(dir, "adapter-spec.json"))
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
	t.Parallel()
	spec := filepath.Join(t.TempDir(), "spec.json")
	if err := os.WriteFile(spec, []byte(`{"bench_cmd":["x"],"harness_files":["gone.c"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := SealedFiles(spec); err == nil {
		t.Fatal("a missing harness file was accepted")
	}
}

func TestCommandFilesFindsScriptsInsideArguments(t *testing.T) {
	t.Parallel()
	dir := filepath.Join(t.TempDir(), "with space")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"check.sh", "opt.py", "bare.py", "plain", "check"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	files, missing := CommandFiles(dir,
		[]string{"sh", "-c", "cd /; '{spec_dir}/check.sh' {source} && {spec_dir}/late.sh >{artifact}"},
		[]string{"python3", "bare.py", "check", "--script={spec_dir}/opt.py", "--url=https://host/x", "./plain", "{source}"})
	slices.Sort(files)
	var want []string
	for _, name := range []string{"bare.py", "check.sh", "opt.py", "plain"} {
		want = append(want, filepath.Join(dir, name))
	}
	if !slices.Equal(files, want) {
		t.Errorf("files = %v, want %v", files, want)
	}
	if want := []string{filepath.Join(dir, "late.sh")}; !slices.Equal(missing, want) {
		t.Errorf("missing = %v, want %v", missing, want)
	}
}
