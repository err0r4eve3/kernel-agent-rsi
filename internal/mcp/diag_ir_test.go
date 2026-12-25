package mcp

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDiagIRFocusedAndRootConfined(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	outsideIR := filepath.Join(outside, "outside.s")
	if err := os.WriteFile(outsideIR, []byte("v_add_f32 v0, v1, v2\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	ctrlIR := filepath.Join(root, "ctrl.s")
	candIR := filepath.Join(root, "cand.s")
	grouped := "v_add_f32 v0, v1, v2\nv_add_f32 v3, v4, v5\nv_xor_b32 v6, v7, v8\nv_xor_b32 v9, v10, v11\n"
	if err := os.WriteFile(ctrlIR, []byte(grouped), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candIR, []byte(grouped), 0o644); err != nil {
		t.Fatal(err)
	}

	s := newRootedServer(t, root)
	s.Focused = true
	s.NoFinish = true

	if !s.offers("diag_ir") {
		t.Fatalf("expected diag_ir to be offered in Focused mode")
	}

	// Valid in-root diff detects ir_noop.
	okArgs, _ := json.Marshal(map[string]any{
		"path":            candIR,
		"control_path":    ctrlIR,
		"format":          "amdgcn",
		"intended_family": "interleave",
	})
	okRes := s.callTool("diag_ir", okArgs)
	if okRes["isError"] != false {
		t.Fatalf("diag_ir failed on valid in-root files: %v", okRes)
	}
	if !strings.Contains(resultText(okRes), `"ir_noop":true`) {
		t.Fatalf("expected ir_noop:true, got %s", resultText(okRes))
	}

	// Out-of-root control_path must be rejected.
	badArgs, _ := json.Marshal(map[string]any{
		"path":         candIR,
		"control_path": outsideIR,
	})
	badRes := s.callTool("diag_ir", badArgs)
	if badRes["isError"] != true {
		t.Fatalf("expected out-of-root control_path rejected, got %v", badRes)
	}
}
