package adapter

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCommandFilesResolvesRepoRootRelativeAndFlagsMissingScripts(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	if err := os.WriteFile(filepath.Join(repo, "go.mod"), []byte("module example.com/test\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	specDir := filepath.Join(repo, "examples", "maca_adapter")
	if err := os.MkdirAll(specDir, 0o755); err != nil {
		t.Fatal(err)
	}
	scriptPath := filepath.Join(specDir, "c600_prefill_dense_adapter.py")
	if err := os.WriteFile(scriptPath, []byte("print('ok')\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Legacy relative command without {spec_dir}/ prefix must still resolve via repo root,
	// while non-existent script paths must surface in missing instead of silently vanishing.
	files, missing := CommandFiles(specDir,
		[]string{"python3", "examples/maca_adapter/c600_prefill_dense_adapter.py", "compile"},
		[]string{"python3", "examples/maca_adapter/missing_helper.py"},
	)
	if len(files) != 1 || files[0] != scriptPath {
		t.Fatalf("expected resolved script %q in files, got files=%v missing=%v", scriptPath, files, missing)
	}
	if len(missing) != 1 {
		t.Fatalf("expected missing_helper.py in missing, got %v", missing)
	}
}
