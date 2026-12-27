package adapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildEnvIsolatesJITCachesByDefault(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cache-abc")
	e := &cmdExec{
		cmdFlags:  cmdFlags{deviceIndex: intPtr(0)},
		workCache: dir,
		specPath:  filepath.Join(dir, "spec.json"),
	}
	e.buildEnv(0)
	joined := strings.Join(e.env, "\n")
	if !strings.Contains(joined, "TORCH_EXTENSIONS_DIR="+filepath.Join(dir, "torch_ext")) {
		t.Fatalf("expected default TORCH_EXTENSIONS_DIR isolation, got:\n%s", joined)
	}
	if !strings.Contains(joined, "TRITON_CACHE_DIR="+filepath.Join(dir, "triton_cache")) {
		t.Fatalf("expected default TRITON_CACHE_DIR isolation, got:\n%s", joined)
	}

	// Explicit IsolateEnv overrides must be respected without duplication.
	e2 := &cmdExec{
		cmdFlags:  cmdFlags{deviceIndex: intPtr(0)},
		workCache: dir,
		specPath:  filepath.Join(dir, "spec.json"),
		spec:      CmdAdapterSpec{IsolateEnv: []string{"TORCH_EXTENSIONS_DIR=/custom/ext"}},
	}
	e2.buildEnv(0)
	count := 0
	for _, kv := range e2.env {
		if strings.HasPrefix(kv, "TORCH_EXTENSIONS_DIR=") {
			count++
			if kv != "TORCH_EXTENSIONS_DIR=/custom/ext" {
				t.Fatalf("unexpected override value: %q", kv)
			}
		}
	}
	if count != 1 {
		t.Fatalf("expected exactly 1 TORCH_EXTENSIONS_DIR entry, got %d", count)
	}
}

func TestExtractELFResourceSummarySidecar(t *testing.T) {
	art := filepath.Join(t.TempDir(), "kernel_shared.so")
	if err := os.WriteFile(art, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(map[string]any{
		"max_regs":          64,
		"max_sgprs":         32,
		"max_smem_bytes":    36864,
		"total_spill_bytes": 16,
	})
	if err := os.WriteFile(art+".resources.json", raw, 0o644); err != nil {
		t.Fatal(err)
	}
	regs, sgprs, spills, smem, sum := ExtractELFResourceSummary(art)
	if regs == nil || *regs != 64 || sgprs == nil || *sgprs != 32 || spills == nil || *spills != 16 || smem == nil || *smem != 36864 {
		t.Fatalf("unexpected sidecar resources: regs=%v sgprs=%v spills=%v smem=%v sum=%q", regs, sgprs, spills, smem, sum)
	}
	if !strings.Contains(sum, "VGPR=64") || !strings.Contains(sum, "spill=16B") {
		t.Fatalf("unexpected summary: %q", sum)
	}
}

func TestParseCheckHotPathAllocs(t *testing.T) {
	if got := parseCheckHotPathAllocs(nil); got != nil {
		t.Fatalf("expected nil for empty stdout, got %v", *got)
	}
	if got := parseCheckHotPathAllocs([]byte(`{"passed":true}`)); got != nil {
		t.Fatalf("expected nil when field missing, got %v", *got)
	}
	if got := parseCheckHotPathAllocs([]byte(`{"passed":true,"hot_path_allocs":null}`)); got != nil {
		t.Fatalf("expected nil when field null, got %v", *got)
	}
	if got := parseCheckHotPathAllocs([]byte(`{"passed":true,"hot_path_allocs":0}`)); got == nil || *got != 0 {
		t.Fatalf("expected 0 pointer, got %v", got)
	}
	if got := parseCheckHotPathAllocs([]byte("log line\n{\"passed\":false,\"hot_path_allocs\":2}\n")); got == nil || *got != 2 {
		t.Fatalf("expected 2 pointer from trailing JSON line, got %v", got)
	}
}

func intPtr(v int) *int { return &v }
