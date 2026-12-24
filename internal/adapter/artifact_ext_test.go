package adapter

import (
	"runtime"
	"testing"
)

func TestResolvedArtifactExt(t *testing.T) {
	// Native executable harness (`cmd[0] == "{artifact}"`) must remain extensionless.
	nativeSpec := CmdAdapterSpec{
		CompileCmd: []string{"cc", "-O2", "{source}", "-o", "{artifact}"},
		CheckCmd:   []string{"{artifact}", "check", "{case}"},
		BenchCmd:   []string{"{artifact}", "bench", "{case}"},
	}
	if got := resolvedArtifactExt(nativeSpec); got != "" {
		t.Fatalf("expected empty ext for native argv[0] binary, got %q", got)
	}

	// Python bridge passing `{artifact}` as a CLI flag (e.g. PyTorch/MACA C++ extension)
	// must default to `.so` (`.pyd` on Windows) so stdlib importlib discovers it.
	pyBridgeSpec := CmdAdapterSpec{
		CompileCmd: []string{"/opt/run_python.sh", "compile_kernel.py", "--source", "{source}", "--artifact", "{artifact}"},
		CheckCmd:   []string{"/opt/run_python.sh", "bridge.py", "check", "--backend", "maca", "--artifact", "{artifact}"},
		BenchCmd:   []string{"/opt/run_python.sh", "bridge.py", "bench", "--backend", "maca", "--artifact", "{artifact}"},
	}
	wantExt := ".so"
	if runtime.GOOS == "windows" {
		wantExt = ".pyd"
	}
	if got := resolvedArtifactExt(pyBridgeSpec); got != wantExt {
		t.Fatalf("expected %q for Python extension bridge, got %q", wantExt, got)
	}

	// Explicit override wins with or without a leading dot.
	explicitSpec := nativeSpec
	explicitSpec.ArtifactExt = "hsaco"
	if got := resolvedArtifactExt(explicitSpec); got != ".hsaco" {
		t.Fatalf("expected .hsaco override, got %q", got)
	}
}
