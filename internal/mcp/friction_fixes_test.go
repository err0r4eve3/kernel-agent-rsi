package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestKBGetInRootMissingDirFallsBackToConfiguredKB(t *testing.T) {
	ws := t.TempDir()
	s := newRootedServer(t, ws)
	s.KBDir = filepath.Join(repoRoot(t), "kb")

	// Exact W6L friction: model passed relative dir="in" which does not exist in workspace.
	raw, _ := json.Marshal(map[string]any{"id": "flash-mla-split-kv-lse", "dir": "in"})
	res := s.callTool("kb_get", raw)
	if res["isError"] != false {
		t.Fatalf("expected kb_get with missing in-root dir=\"in\" to fall back to configured KB, got %v", res)
	}
	if !strings.Contains(resultText(res), `"found":true`) {
		t.Fatalf("expected card found via fallback, got %s", resultText(res))
	}

	// Out-of-root dir must remain strictly rejected.
	outside := filepath.Join(t.TempDir(), "outside-kb")
	badRaw, _ := json.Marshal(map[string]any{"id": "flash-mla-split-kv-lse", "dir": outside})
	if badRes := s.callTool("kb_get", badRaw); badRes["isError"] != true {
		t.Fatalf("expected out-of-root dir rejected, got %v", badRes)
	}
}

func TestDiagIRResolvesNestedCacheArtifact(t *testing.T) {
	root := t.TempDir()
	cacheDir := filepath.Join(root, "eval", "shared-caches", "cache-0d053026")
	nested := filepath.Join(cacheDir, "triton-hash-abc123")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	asm := "v_add_f32 v0, v1, v2\nv_mul_f32 v3, v0, v4\n"
	actualFile := filepath.Join(nested, "_chunked_linear_attn_fwd.amdgcn")
	if err := os.WriteFile(actualFile, []byte(asm), 0o644); err != nil {
		t.Fatal(err)
	}

	s := newRootedServer(t, root)
	// Exact W6L friction: model guessed flat cacheDir/<kernel>.amdgcn while Triton placed it in nested hash subdir.
	guessedPath := filepath.Join(cacheDir, "_chunked_linear_attn_fwd.amdgcn")
	args, _ := json.Marshal(map[string]any{
		"path":   guessedPath,
		"format": "amdgcn",
	})
	res := s.callTool("diag_ir", args)
	if res["isError"] != false {
		t.Fatalf("expected diag_ir to resolve nested cache artifact, got %v", res)
	}

	// Directory path should also resolve the IR file within it.
	dirArgs, _ := json.Marshal(map[string]any{
		"path":   cacheDir,
		"format": "amdgcn",
	})
	dirRes := s.callTool("diag_ir", dirArgs)
	if dirRes["isError"] != false {
		t.Fatalf("expected diag_ir on cache dir to succeed, got %v", dirRes)
	}
}
