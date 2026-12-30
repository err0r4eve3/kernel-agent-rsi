package adapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestCanPrecompileUnlockedDistinguishesAOTArtifactFromGPUJITCompile(t *testing.T) {
	t.Parallel()
	cli, err := precompileCLI()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	aotPath := filepath.Join(dir, "aot.json")
	aotRaw, _ := json.Marshal(CmdAdapterSpec{
		CompileCmd: []string{"cc", "{source}", "-o", "{artifact}"},
		CheckCmd:   []string{"{artifact}", "--check"},
		BenchCmd:   []string{"{artifact}", "--bench"},
	})
	_ = os.WriteFile(aotPath, aotRaw, 0o644)
	aot := &Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", aotPath}}
	if !aot.CanPrecompile() || !aot.CanPrecompileUnlocked() {
		t.Fatalf("AOT {artifact} adapter must allow unlocked precompile: pre=%v unlocked=%v", aot.CanPrecompile(), aot.CanPrecompileUnlocked())
	}

	jitPath := filepath.Join(dir, "jit.json")
	jitRaw, _ := json.Marshal(CmdAdapterSpec{
		CompileCmd: []string{"python3", "fi_harness.py", "compile", "--source", "{source}", "--artifact", "{artifact}"},
		CheckCmd:   []string{"python3", "fi_harness.py", "check", "--source", "{source}"},
		BenchCmd:   []string{"python3", "fi_harness.py", "bench", "--source", "{source}"},
	})
	_ = os.WriteFile(jitPath, jitRaw, 0o644)
	jit := &Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", jitPath}}
	if !jit.CanPrecompile() || jit.CanPrecompileUnlocked() {
		t.Fatalf("GPU-executing JIT compile_cmd without {artifact} consumer must not run unlocked: pre=%v unlocked=%v", jit.CanPrecompile(), jit.CanPrecompileUnlocked())
	}
}
