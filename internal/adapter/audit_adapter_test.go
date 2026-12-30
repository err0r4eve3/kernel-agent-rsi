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

func TestSealedFilesAndResolveProfileCmd(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	profScript := filepath.Join(dir, "prof_helper.py")
	benchScript := filepath.Join(dir, "bench_helper.py")
	for _, p := range []string{profScript, benchScript} {
		if err := os.WriteFile(p, []byte("print('ok')\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	specPath := filepath.Join(dir, "adapter-spec.json")
	specJSON := `{
  "bench_cmd": ["python3", "{spec_dir}/bench_helper.py", "--source", "{source}", "--case", "{case}", "--samples", "{samples}"],
  "profile_cmd": ["python3", "{spec_dir}/prof_helper.py", "profile", "--source", "{source}", "--case", "{case}", "--cache-dir", "{cache_dir}"]
}`
	if err := os.WriteFile(specPath, []byte(specJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	sealed, missing, err := SealedFiles(specPath)
	if err != nil || len(missing) != 0 {
		t.Fatalf("SealedFiles err=%v missing=%v", err, missing)
	}
	hasProf := false
	for _, s := range sealed {
		if s == profScript {
			hasProf = true
		}
	}
	if !hasProf {
		t.Fatalf("expected profile_cmd script %q in sealed files, got %v", profScript, sealed)
	}
	runner := &Runner{BridgeCmd: []string{"karsi", "adapter-cmd", "--spec", specPath}}
	got := runner.ResolveProfileCmd()
	if len(got) < 3 || got[1] != profScript {
		t.Fatalf("expected expanded profile_cmd with %q, got %v", profScript, got)
	}

	// Compiled C++/CUDA/MACA adapter without explicit profile_cmd must synthesize an {artifact}-resolved
	// 2-sample warm bench_cmd template and expose isolate_env + deterministic artifact path.
	compiledSpecPath := filepath.Join(dir, "compiled-spec.json")
	compiledJSON := `{
  "compile_cmd": ["/bin/sh", "-c", "true", "{source}", "-o", "{artifact}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"],
  "isolate_env": ["MACA_PATH=/opt/maca", "LD_LIBRARY_PATH={spec_dir}/lib"]
}`
	if err := os.WriteFile(compiledSpecPath, []byte(compiledJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	cRunner := &Runner{BridgeCmd: []string{"karsi", "adapter-cmd", "--spec", compiledSpecPath}}
	cCmd := cRunner.ResolveProfileCmd()
	if len(cCmd) == 0 || cCmd[0] != filepath.Join("{cache_dir}", "kernel_shared") {
		t.Fatalf("expected compiled ResolveProfileCmd to target {cache_dir}/kernel_shared, got %v", cCmd)
	}
	if art := cRunner.ExpectedArtifactPath("/tmp/cache-abc", 1); art != filepath.Join("/tmp/cache-abc", "kernel_shared") {
		t.Fatalf("unexpected ExpectedArtifactPath: %q", art)
	}
	isoEnv := cRunner.ResolveIsolateEnv()
	if len(isoEnv) != 2 || isoEnv[1] != "LD_LIBRARY_PATH="+filepath.Join(dir, "lib") {
		t.Fatalf("unexpected ResolveIsolateEnv: %v", isoEnv)
	}
}
