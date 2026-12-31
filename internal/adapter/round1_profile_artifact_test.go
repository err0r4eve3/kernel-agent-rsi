package adapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestResolveProfileCmdExpandsArtifactInExplicitProfileCmd(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	specPath := filepath.Join(dir, "adapter.json")
	spec := map[string]any{
		"compile_cmd":  []string{"nvcc", "-O3", "{source}", "-o", "{artifact}"},
		"check_cmd":    []string{"{artifact}", "--check", "{case}"},
		"bench_cmd":    []string{"{artifact}", "--bench", "{case}"},
		"profile_cmd":  []string{"{artifact}", "--profile", "{case}"},
		"artifact_ext": ".bin",
	}
	b, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(specPath, b, 0o644); err != nil {
		t.Fatal(err)
	}
	r := &Runner{BridgeCmd: []string{"kernel-agent-rsi", "adapter-exec", "--spec", specPath}}
	got := r.ResolveProfileCmd()
	if len(got) == 0 {
		t.Fatal("expected non-empty resolved profile_cmd")
	}
	if strings.Contains(strings.Join(got, " "), "{artifact}") {
		t.Fatalf("explicit profile_cmd left unexpanded {artifact}: %v", got)
	}
	if !strings.Contains(got[0], "kernel_shared.bin") {
		t.Fatalf("expected artifact template with kernel_shared.bin, got %v", got)
	}
}
